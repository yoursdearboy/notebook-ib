from langchain_core.messages import HumanMessage, SystemMessage

from notebook.models import ExtractiveChatModel, LocalChatModel, init_chat_model


def test_extractive_model_answers_with_top_passage_and_citation() -> None:
    prompt = [
        SystemMessage(content="rules"),
        HumanMessage(
            content="Question: q\n\nNumbered evidence:\n\n"
            "[1] Source: a.txt (lines 1-2)\nEvidence text:\nThe comet was green.\nIt was bright.\n\n"
            "[2] Source: b.txt (lines 1-1)\nEvidence text:\nOther."
        ),
    ]

    answer = init_chat_model("extractive:top-passage").invoke(prompt).text

    assert answer == "The comet was green. It was bright. [1]"


def test_extractive_provider_is_built_locally() -> None:
    assert isinstance(init_chat_model("extractive:top-passage"), ExtractiveChatModel)


def test_extractive_model_truncates_long_passages() -> None:
    prompt = [
        HumanMessage(content="[1] Source: a (x)\nEvidence text:\n" + "word " * 500)
    ]

    answer = ExtractiveChatModel(max_chars=20).invoke(prompt).text

    assert answer.endswith("… [1]")


def test_local_huggingface_model_returns_only_a_complete_answer(monkeypatch) -> None:
    requested: dict[str, object] = {}

    def from_model_id(model_id: str, **kwargs: object) -> str:
        requested.update(kwargs, model_id=model_id)
        return "model"

    monkeypatch.setattr(LocalChatModel, "from_model_id", from_model_id)

    assert init_chat_model("huggingface:org/model") == "model"
    assert requested["model_id"] == "org/model"
    settings = requested["pipeline_kwargs"]
    # The pipeline default echoes the prompt, whose markers would pass as citations.
    assert settings["return_full_text"] is False
    assert settings["max_new_tokens"] >= 1024
    assert settings["do_sample"] is False


def test_local_huggingface_prompt_disables_thinking() -> None:
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return repr(sorted(kwargs.items()))

    model = LocalChatModel.model_construct(tokenizer=Tokenizer())

    prompt = model._to_chat_prompt([HumanMessage(content="q")])

    assert "('enable_thinking', False)" in prompt
