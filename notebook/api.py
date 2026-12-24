"""OpenAI-compatible HTTP API over the RAG graph, for use with Open WebUI."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from langchain.embeddings import init_embeddings
from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict

from notebook.asset_citations import asset_embed_url
from notebook.config import Config
from notebook.conversation import Turn
from notebook.models import init_chat_model
from notebook.rag import IndexStore, RagState, Reference, build_graph, build_references

__all__ = ["create_app"]

logger = logging.getLogger(__name__)

MODEL_ID = "notebook-rag"


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = MODEL_ID
    messages: list[ChatMessage]
    stream: bool = False


def _text(content: str | list[dict[str, Any]] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(
        part.get("text", "") for part in content if part.get("type") == "text"
    )


def _turn_documents(message: ChatMessage) -> tuple[Document, ...]:
    """The documents behind the [n] markers of an earlier reply.

    Always empty: Open WebUI sends back only the role and text of earlier
    messages, not the source events we emitted, and any other field comes from
    the client and is not trusted.
    """
    return ()


def _chat_input(messages: list[ChatMessage]) -> RagState:
    """The latest question and the user and assistant turns before it."""
    turns: list[Turn] = []
    sources: dict[int, tuple[Document, ...]] = {}
    question: int | None = None
    for message in messages:
        text = _text(message.content).strip()
        if text and message.role in ("user", "assistant"):
            if message.role == "user":
                question = len(turns)
            elif documents := _turn_documents(message):
                sources[len(turns)] = documents
            turns.append(Turn(message.role, text))
    if question is None:
        raise HTTPException(status_code=400, detail="No user message found.")
    history = tuple(turns[:question])
    return {
        "question": turns[question].text,
        "history": history,
        "sources": sources,
        # A chat opens with a question, so a leading reply means turns are missing.
        "incomplete": bool(history) and history[0].role == "assistant",
    }


def _completion(completion_id: str, created: int, answer: str) -> dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _source_event(reference: Reference) -> dict[str, Any]:
    """An Open WebUI citation event; one per chunk so [n] markers line up."""
    path = reference["path"]
    title = reference["title"] or f"{Path(path).name} ({reference['location']})"
    source = {"id": f"{path}#{reference['index']}", "name": title}
    if embed_url := asset_embed_url(path, reference["location"], reference["title"]):
        source["embed_url"] = embed_url
    return {
        "type": "source",
        "data": {
            "source": source,
            "document": [reference["content"]],
            "metadata": [{"source": source["id"], "name": title, "file_path": path}],
        },
    }


def _stream(
    completion_id: str,
    created: int,
    answer: str,
    references: list[Reference] | None = None,
) -> Iterator[str]:
    def chunk(
        delta: dict[str, Any],
        finish: Literal["stop"] | None = None,
        **extra: Any,
    ) -> str:
        payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": MODEL_ID,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            **extra,
        }
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    yield chunk({"role": "assistant", "content": ""})
    for reference in references or []:
        yield chunk({}, event=_source_event(reference))
    yield chunk({"content": answer})
    yield chunk({}, "stop")
    yield "data: [DONE]\n\n"


def create_app(config: Config | None = None) -> FastAPI:
    config = config or Config.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg = config
        store = IndexStore(cfg, init_embeddings(cfg.embedding_model))
        app.state.store = store
        app.state.graph = build_graph(
            store, init_chat_model(cfg.chat_model), cfg.retrieval_k
        )
        try:
            yield
        finally:
            store.close()

    app = FastAPI(title="notebook RAG", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": MODEL_ID,
                    "name": "Bioinformatics Institute",
                    "object": "model",
                    "created": 0,
                    "owned_by": "notebook",
                }
            ],
        }

    # Sync handler: FastAPI runs it in a worker thread, so the blocking graph
    # call does not stall the event loop.
    @app.post("/v1/chat/completions")
    def chat_completions(request: ChatCompletionRequest):
        chat = _chat_input(request.messages)
        references: list[Reference] = []
        try:
            state = app.state.graph.invoke(chat)
            # Open WebUI shows references as citations, so they are sent as
            # events rather than appended to the answer text.
            answer = state["answer"]
            references = build_references(state.get("documents", []))
        except Exception as exc:
            logger.exception("RAG request failed")
            # Surface errors (e.g. "index not initialized") in the chat itself.
            references = []
            answer = f"Error: {exc}"
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        if request.stream:
            return StreamingResponse(
                _stream(completion_id, created, answer, references),
                media_type="text/event-stream",
            )
        return _completion(completion_id, created, answer)

    return app

