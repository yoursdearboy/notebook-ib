"""Chat model factory with a dependency-free local backend for development."""

import re
from typing import Any

from langchain.chat_models import init_chat_model as init_provider_chat_model
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_huggingface import ChatHuggingFace

__all__ = ["ExtractiveChatModel", "LocalChatModel", "init_chat_model"]

_EVIDENCE = re.compile(
    r"^\[(\d+)\] Source: [^\n]*\n(?:Evidence text:\n)?(.*?)(?=\n\n\[\d+\] Source: |\Z)",
    re.DOTALL | re.MULTILINE,
)


class ExtractiveChatModel(BaseChatModel):
    """Answers with the top retrieved passage instead of generating text.

    It needs no LLM, credentials, or downloads, and its output shows exactly
    what retrieval returned, so it is useful for developing the pipeline.
    """

    max_chars: int = 600

    @property
    def _llm_type(self) -> str:
        return "extractive"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt = str(messages[-1].content)
        match = _EVIDENCE.search(prompt)
        if match is None:
            text = "No evidence found in the prompt."
        else:
            passage = " ".join(match.group(2).split())
            if len(passage) > self.max_chars:
                passage = passage[: self.max_chars].rstrip() + "…"
            text = f"{passage} [{match.group(1)}]"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


class LocalChatModel(ChatHuggingFace):
    """A Hugging Face model in this process, asked to answer without reasoning out loud."""

    def _to_chat_prompt(self, messages: list[BaseMessage]) -> str:
        # Templates without a thinking mode, unlike Qwen3's, ignore the flag.
        return self.tokenizer.apply_chat_template(
            [self._to_chatml_format(message) for message in messages],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )


def init_chat_model(model: str) -> BaseChatModel:
    """Build `extractive:<name>` and `huggingface:<id>` here; defer the rest to LangChain."""
    if model.startswith("extractive:"):
        return ExtractiveChatModel()
    if model.startswith("huggingface:"):
        return LocalChatModel.from_model_id(
            model.removeprefix("huggingface:"),
            task="text-generation",
            pipeline_kwargs={
                "max_new_tokens": 1536,
                "return_full_text": False,
                "do_sample": False,
            },
        )
    return init_provider_chat_model(model)
