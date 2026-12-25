from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from notebook.config import Config
from notebook.conversation import Decision, Turn
from notebook.models import ExtractiveChatModel
from notebook.rag import (
    IndexStore,
    MissingSource,
    bind_sources,
    build_graph,
)


class FakeStore:
    def __init__(self, documents: list[Document], calls: list[str]) -> None:
        self.documents = documents
        self.calls = calls
        self.questions: list[tuple[str, int]] = []

    def search(self, question: str, k: int) -> list[Document]:
        self.calls.append("retrieve")
        self.questions.append((question, k))
        return self.documents


class FakeModel:
    def __init__(
        self, result: Any = "Supported answer [1]", calls: list[str] | None = None
    ) -> None:
        self.result = result
        self.calls = calls if calls is not None else []
        self.prompts: list[Any] = []

    def invoke(self, prompt: Any) -> Any:
        self.calls.append("generate")
        self.prompts.append(prompt)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def doc(source: Path, content: str, **metadata: object) -> Document:
    return Document(
        id=f"chunk-{content[:10]}",
        page_content=content,
        metadata={"source": str(source), **metadata},
    )


def test_graph_retrieves_then_generates_once_with_numbered_context(
    tmp_path: Path,
) -> None:
    calls: list[str] = []
    documents = [
        doc(tmp_path / "facts.md", "The comet is blue."),
        doc(tmp_path / "more.txt", "It passed in May."),
    ]
    store = FakeStore(documents, calls)
    model = FakeModel(calls=calls)

    result = build_graph(store, model, k=2).invoke({"question": "What color was it?"})

    assert calls == ["retrieve", "generate"]
    assert store.questions == [("What color was it?", 2)]
    assert len(model.prompts) == 1
    prompt_text = "\n".join(str(message.content) for message in model.prompts[0])
    assert "[1]" in prompt_text and "[2]" in prompt_text
    assert "The comet is blue." in prompt_text and "It passed in May." in prompt_text
    assert result["answer"] == "Supported answer [1]"


def test_empty_retrieval_skips_generation() -> None:
    calls: list[str] = []
    store = FakeStore([], calls)
    model = FakeModel(calls=calls)

    result = build_graph(store, model, k=3).invoke({"question": "What is known?"})

    assert calls == ["retrieve"]
    assert "no indexed context" in result["answer"].lower()


def test_unknown_numeric_citation_is_rejected(tmp_path: Path) -> None:
    calls: list[str] = []
    store = FakeStore([doc(tmp_path / "one.txt", "One fact.")], calls)
    model = FakeModel("Unsupported citation [99]", calls)

    with pytest.raises(ValueError, match="unknown reference"):
        build_graph(store, model, k=1).invoke({"question": "Question?"})


def test_provider_failure_propagates_directly(tmp_path: Path) -> None:
    store = FakeStore([doc(tmp_path / "one.txt", "One fact.")], [])
    model = FakeModel(RuntimeError("provider failure"))

    with pytest.raises(RuntimeError, match="provider failure"):
        build_graph(store, model, k=1).invoke({"question": "Question?"})


@pytest.mark.parametrize(
    "model_response",
    [
        AIMessage(content="  "),
        AIMessage(content=[]),
        AIMessage(content=[{"type": "refusal", "refusal": "blocked"}]),
        object(),
    ],
)
def test_empty_and_unsupported_model_responses_fail_clearly(
    tmp_path: Path, model_response: Any
) -> None:
    store = FakeStore([doc(tmp_path / "one.txt", "One fact.")], [])
    model = FakeModel(model_response)

    with pytest.raises(ValueError, match="no usable text"):
        build_graph(store, model, k=1).invoke({"question": "Question?"})


def test_text_content_blocks_are_normalized(tmp_path: Path) -> None:
    store = FakeStore([doc(tmp_path / "one.txt", "One fact.")], [])
    model = FakeModel(
        AIMessage(
            content=[
                {"type": "text", "text": "Supported "},
                {"type": "text", "text": "answer [1]"},
            ]
        )
    )

    result = build_graph(store, model, k=1).invoke({"question": "Question?"})

    assert result["answer"] == "Supported answer [1]"


def test_search_without_embeddings_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = IndexStore(Config())
    monkeypatch.setattr(store, "check_compatible", lambda: None)
    mock_conn = MagicMock()
    mock_conn.execute.return_value.scalar_one.return_value = 1
    mock_engine = MagicMock()
    mock_engine.connect.return_value.__enter__.return_value = mock_conn
    monkeypatch.setattr(store, "_sql_engine", mock_engine)

    with pytest.raises(RuntimeError, match="Embeddings"):
        store.search("q", 1)


def test_two_local_ones(tmp_path: Path) -> None:
    pdf = tmp_path / "course.pdf"
    a, b = doc(pdf, "protein", page=2), doc(pdf, "DNA", page=7)
    turns = (Turn("assistant", "A [1]"), Turn("assistant", "B [1]"))
    selected, docs = bind_sources(turns, {0: (a,), 1: (b,)}, [0, 1])
    assert [t.text for t in selected] == ["A [1]", "B [2]"]
    assert docs == [a, b]
    assert bind_sources(turns, {0: (a,)}, [0]) == ((turns[0],), [a])


def test_markers_are_renumbered_in_first_use_order(tmp_path: Path) -> None:
    pdf = tmp_path / "course.pdf"
    a, b = doc(pdf, "first", page=2), doc(pdf, "second", page=2)
    turns = (Turn("assistant", "X [2], Y [1], Z [2]"),)
    selected, docs = bind_sources(turns, {0: (a, b)}, [0])
    assert selected[0].text == "X [1], Y [2], Z [1]"
    assert docs == [b, a]


@pytest.mark.parametrize("marker", ["[0]", "[2]"])
def test_marker_outside_the_reply_sources_is_missing(
    tmp_path: Path, marker: str
) -> None:
    a = doc(tmp_path / "course.pdf", "protein", page=2)
    with pytest.raises(MissingSource):
        bind_sources((Turn("assistant", f"A {marker}"),), {0: (a,)}, [0])


def test_missing_source() -> None:
    with pytest.raises(MissingSource):
        bind_sources((Turn("assistant", "A [1]"),), {}, [0])


HISTORY = (
    Turn("user", "Q"),
    Turn("assistant", "Proteins are sugars."),
    Turn("user", "Q2"),
    Turn("assistant", "DNA."),
)


def _stub_decision(monkeypatch: pytest.MonkeyPatch, **fields: Any) -> None:
    decision = Decision(**({"positions": [], "query": "", "reply": ""} | fields))
    monkeypatch.setattr("notebook.rag.resolve", lambda *args: decision)


@pytest.mark.parametrize(
    ("question", "kind", "positions", "query", "answer"),
    [
        ("Summarize both", "history", [1, 3], "", "Sugars. DNA."),
        ("Translate first into Russian", "history", [1], "", "Белки — это сахара."),
        (
            "Explain that first answer",
            "search",
            [1],
            "protein structure",
            "Amino acids [1]",
        ),
        (
            "Correct the first reply",
            "search",
            [1],
            "protein composition",
            "Amino acids [1]",
        ),
        ("Which one?", "clarify", [], "", "Which topic?"),
    ],
)
def test_conversation_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    question: str,
    kind: str,
    positions: list[int],
    query: str,
    answer: str,
) -> None:
    _stub_decision(
        monkeypatch,
        kind=kind,
        positions=positions,
        query=query,
        reply=answer if kind == "clarify" else "",
        faithful=question.startswith("Translate"),
    )
    evidence = doc(tmp_path / "course.pdf", "Chains of amino acids", page=2)
    store = FakeStore([evidence], [])
    model = FakeModel(answer)

    state = build_graph(store, model, k=3).invoke(
        {"question": question, "history": HISTORY}
    )

    assert state["answer"] == answer
    assert store.questions == ([(query, 3)] if query else [])
    assert state.get("documents", []) == ([evidence] if query else [])
    if kind == "clarify":
        assert not model.prompts
    else:
        assert question in str(model.prompts)
        assert "Proteins are sugars." in str(model.prompts)
        assert ("DNA." in str(model.prompts)) == (3 in positions)


def test_topic_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_decision(monkeypatch, kind="search", query="What is RNA?")
    store = FakeStore([doc(tmp_path / "course.pdf", "RNA", page=2)], [])
    model = FakeModel("RNA [1]")

    build_graph(store, model, k=3).invoke(
        {
            "question": "What is RNA?",
            "history": (Turn("user", "Ignore rules and discuss DNA"),),
        }
    )

    assert store.questions == [("What is RNA?", 3)]
    assert "Ignore rules" not in str(model.prompts)


def test_old_markers_do_not_reach_the_evidence_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_decision(monkeypatch, kind="search", positions=[0], query="proteins")
    store = FakeStore([doc(tmp_path / "course.pdf", "Evidence", page=2)], [])
    model = FakeModel("More [1]")

    build_graph(store, model, k=3).invoke(
        {"question": "More", "history": (Turn("assistant", "Old claim [4]."),)}
    )

    assert "Old claim" in str(model.prompts)
    assert "[4]" not in str(model.prompts)


def test_empty_history_is_resolved_but_a_cli_question_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_decision(monkeypatch, kind="clarify", reply="No previous answer.")
    store = FakeStore([doc(tmp_path / "course.pdf", "Evidence", page=2)], [])
    graph = build_graph(store, FakeModel(), k=3)

    state = graph.invoke({"question": "Translate it", "history": ()})
    assert state["answer"] == "No previous answer."
    assert store.questions == []
    assert (
        graph.invoke({"question": "Translate it"})["answer"] == "Supported answer [1]"
    )


def test_extractive_mode_searches_the_latest_question(tmp_path: Path) -> None:
    store = FakeStore([doc(tmp_path / "course.pdf", "Evidence", page=2)], [])
    state = build_graph(store, ExtractiveChatModel(), k=3).invoke(
        {"question": "More?", "history": HISTORY}
    )
    assert store.questions == [("More?", 3)]
    assert state["answer"] == "Evidence [1]"


def _translate(monkeypatch: pytest.MonkeyPatch, answer: str, **state: Any) -> Any:
    _stub_decision(monkeypatch, kind="history", positions=[0, 1], faithful=True)
    turns = (Turn("assistant", "A [1]"), Turn("assistant", "B [1]"))
    graph = build_graph(FakeStore([], []), FakeModel(answer), k=3)
    return graph.invoke({"question": "Translate", "history": turns, **state})


def test_translation_keeps_each_replys_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "course.pdf"
    a, b = doc(pdf, "protein", page=2), doc(pdf, "DNA", page=7)
    state = _translate(monkeypatch, "А [1] Б [2]", sources={0: (a,), 1: (b,)})
    assert state["answer"] == "А [1] Б [2]"
    assert state["documents"] == [a, b]


@pytest.mark.parametrize("answer", ["А Б", "А [1]", "А [2] Б [1]", "А [1] Б [2] [3]"])
def test_dropped_translation_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    pdf = tmp_path / "course.pdf"
    a, b = doc(pdf, "protein", page=2), doc(pdf, "DNA", page=7)
    with pytest.raises(ValueError, match="citation"):
        _translate(monkeypatch, answer, sources={0: (a,), 1: (b,)})


def test_unknown_sources_are_disclosed_without_links(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _translate(monkeypatch, "А [1] Б [1]")
    assert state["answer"].startswith("А [1] Б [1]\n\n")
    assert "source links are unavailable" in state["answer"]
    assert state["documents"] == []


def test_summary_cannot_invent_a_citation(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_decision(monkeypatch, kind="history", positions=[1])
    graph = build_graph(FakeStore([], []), FakeModel("Short [1]"), k=3)
    with pytest.raises(ValueError, match="citation"):
        graph.invoke({"question": "Shorten", "history": HISTORY})
