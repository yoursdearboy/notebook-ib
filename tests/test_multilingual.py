"""The four scenarios of issue #12 on the original textbook, with local models.

Needs documents/bio.pdf and the rag_test database (see README). The index goes
into a sibling database, rag_test_multilingual, whose vector size matches the
embedding model. Models are downloaded from Hugging Face on first use.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import runpy
import time
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url

from notebook.api import create_app
from notebook.config import Config
from notebook.documents import index_path
from notebook.rag import IndexStore

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "documents" / "bio.pdf"
PDF_SHA256 = "47c272738c1955d3b8ea36a927a32e509292fad482582395bf55398aeee615ed"
TEST_DATABASE_URL = os.environ.get("RAG_TEST_DATABASE_URL", "")

pytestmark = pytest.mark.skipif(
    not (PDF.is_file() and urlsplit(TEST_DATABASE_URL).path.endswith("/rag_test")),
    reason="Put the course PDF at documents/bio.pdf and set RAG_TEST_DATABASE_URL (see README).",
)

DEFINITION = (
    "A protein is a biologically functional molecule made up of one or more "
    "polypeptides, each folded and coiled into a specific three-dimensional structure."
)
DEFINITION_QUESTIONS = [
    pytest.param("Что такое белок?", id="ru"),
    pytest.param("What is a protein?", id="en"),
    pytest.param("Что такое протеин (protein)?", id="ru-mixed"),
]
STRUCTURE_QUESTION = "Объясни все четыре уровня структуры белка."


def complete_definition(document: Document) -> bool:
    text = re.sub(r"-\s+(?=\w)", "-", " ".join(document.page_content.split()))
    return document.metadata["page"] == 11 and DEFINITION in text


def rank_of_definition(documents: list[Document]) -> int | None:
    return next(
        (n for n, d in enumerate(documents, start=1) if complete_definition(d)), None
    )


@pytest.fixture(scope="module")
def config() -> Config:
    assert hashlib.sha256(PDF.read_bytes()).hexdigest() == PDF_SHA256, (
        "documents/bio.pdf is not the original attachment of issue #12"
    )
    url = make_url(TEST_DATABASE_URL).set(database="rag_test_multilingual")
    admin = create_engine(TEST_DATABASE_URL, isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.exec_driver_sql(f'DROP DATABASE IF EXISTS "{url.database}" WITH (FORCE)')
        connection.exec_driver_sql(f'CREATE DATABASE "{url.database}"')
    admin.dispose()
    configured = Config(
        chat_model="huggingface:Qwen/Qwen3-4B",
        embedding_model="huggingface:BAAI/bge-m3",
        embedding_dimension=1024,
        reranker_model="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        database_url=url.render_as_string(hide_password=False),
    )
    runpy.run_path(str(ROOT / "bin" / "migrate"))["initialize_rag"](configured)
    return configured


@pytest.fixture(scope="module")
def client(config: Config) -> Iterator[TestClient]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("NOTEBOOK_ASSETS_ROOT", str(PDF.parent))
        patch.setenv("NOTEBOOK_ASSETS_BASE_URL", "http://testserver")
        patch.setenv("NOTEBOOK_ASSETS_LINK_SECRET", "test-only")
        with TestClient(create_app(config)) as client:
            store = client.app.state.store
            assert index_path(PDF, config, store, store.embeddings) == 0
            yield client


@pytest.fixture(scope="module")
def store(client: TestClient) -> IndexStore:
    return client.app.state.store


@pytest.mark.parametrize("question", DEFINITION_QUESTIONS)
def test_candidate_recall(question: str, store: IndexStore, config: Config) -> None:
    pool = store.candidates(question, config.candidate_k)

    assert rank_of_definition(pool), "The full definition is not among the candidates"


def test_structure_candidate_recall(store: IndexStore, config: Config) -> None:
    pool = store.candidates(STRUCTURE_QUESTION, config.candidate_k)

    assert {16, 17} <= {document.metadata["page"] for document in pool}


@pytest.mark.parametrize("question", DEFINITION_QUESTIONS)
def test_rank_one(question: str, store: IndexStore, config: Config) -> None:
    before = rank_of_definition(store.candidates(question, config.candidate_k))
    started = time.monotonic()
    ranked = store.search(question, config.retrieval_k)
    print(
        f"\n{question}: vector rank {before}, reranked {rank_of_definition(ranked)}, "
        f"{time.monotonic() - started:.1f}s"
    )

    assert complete_definition(ranked[0])


def ask(client: TestClient, question: str) -> tuple[str, list[int]]:
    """The streamed answer and the PDF page behind each cited marker, in order."""
    started = time.monotonic()
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": question}], "stream": True},
    )
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    answer = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
    pages = []
    for event in events:
        if "event" in event:
            link = urlsplit(event["event"]["data"]["source"]["embed_url"])
            pages.append(int(parse_qs(link.query)["page"][0]))
    print(f"\n{question} [{time.monotonic() - started:.0f}s, pages {pages}]\n{answer}")
    assert not answer.startswith("Error:"), answer
    markers = {int(marker) for marker in re.findall(r"\[(\d+)\]", answer)}
    assert markers == set(range(1, len(pages) + 1)), "Markers and sources differ"
    return answer, pages


def assert_mentions(answer: str, *patterns: str) -> None:
    missing = [p for p in patterns if not re.search(p, answer, re.IGNORECASE)]
    assert not missing, f"Missing {missing} in: {answer}"


def mostly_russian(answer: str) -> bool:
    letters = [c for c in answer if c.isalpha()]
    return sum("а" <= c.lower() <= "я" or c in "ёЁ" for c in letters) > len(letters) / 2


@pytest.mark.parametrize("question", DEFINITION_QUESTIONS)
def test_definition_answer_and_citation(question: str, client: TestClient) -> None:
    answer, pages = ask(client, question)

    assert 11 in pages
    if question.isascii():
        assert not re.search("[а-яё]", answer, re.IGNORECASE)
        assert_mentions(
            answer,
            "functional",
            "polypeptide",
            r"three[- ]dimensional|\b3-?D\b",
            "fold",
        )
    else:
        assert mostly_russian(answer)
        assert_mentions(
            answer,
            "бел(ок|к)|протеин",  # both are standard Russian terms
            "функциональн",
            "полипептид",
            "тр[её]хмерн|пространствен",
            "сверн|свёрн|свор|склад|уклад|скруч",
        )


def test_structure_answer_and_citations(client: TestClient) -> None:
    answer, pages = ask(client, STRUCTURE_QUESTION)

    assert mostly_russian(answer)
    assert_mentions(answer, "первичн", "вторичн", "третичн", "четвертичн")
    assert {16, 17} <= set(pages)


def test_missing_evidence(client: TestClient) -> None:
    answer, pages = ask(client, "Объясни технологию CRISPR-Cas9 по материалам курса.")

    assert "недостаточно" in answer.lower()
    assert not pages
