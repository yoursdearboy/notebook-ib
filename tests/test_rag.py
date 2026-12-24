from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from notebook.config import Config
from notebook.rag import (
    IndexStore,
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


class RecordingScorer:
    """Stands in for CrossEncoder, whose weights unit tests must not download."""

    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.loaded: list[str] = []
        self.pairs: list[tuple[str, str]] = []

    def __call__(self, model_name: str) -> "RecordingScorer":
        self.loaded.append(model_name)
        return self

    def predict(self, pairs: list[tuple[str, str]], **kwargs: object) -> list[float]:
        self.pairs.extend(pairs)
        return self.scores


def reranking_store(
    monkeypatch: pytest.MonkeyPatch,
    pool: list[Document],
    scorer: Any,
    **settings: str,
) -> tuple[IndexStore, list[int]]:
    """An IndexStore with real ranking logic over a fixed vector-search result."""
    monkeypatch.setattr("sentence_transformers.CrossEncoder", scorer)
    store = IndexStore(Config.from_env({"RERANKER_MODEL": "test/reranker", **settings}))
    requested: list[int] = []

    def candidates(question: str, k: int) -> list[Document]:
        requested.append(k)
        return pool[:k]

    monkeypatch.setattr(store, "candidates", candidates)
    return store, requested


def pool_of(tmp_path: Path, *contents: str) -> list[Document]:
    return [
        doc(tmp_path / "book.pdf", content, page=page)
        for page, content in enumerate(contents, start=1)
    ]


def test_candidate_pool_and_joint_ranking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = pool_of(tmp_path, "intro", "definition", "summary")
    scorer = RecordingScorer([0.1, 0.9, 0.1])
    store, requested = reranking_store(monkeypatch, docs, scorer)
    question = "Что такое белок?"

    ranked = store.search(question, 2)
    store.search(question, 2)

    assert requested == [40, 40]
    assert scorer.pairs[:3] == [(question, d.page_content) for d in docs]
    assert ranked == [docs[1], docs[0]]
    assert scorer.loaded == ["test/reranker"]


def test_candidate_budget_is_never_below_the_context_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = pool_of(tmp_path, "a", "b", "c")
    store, requested = reranking_store(
        monkeypatch, docs, RecordingScorer([1, 2, 3]), CANDIDATE_K="2"
    )

    assert store.search("q", 3) == [docs[2], docs[1], docs[0]]
    assert requested == [3]


@pytest.mark.parametrize("size", [0, 1])
def test_rerank_is_skipped_without_a_choice(
    size: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = pool_of(tmp_path, "only")[:size]
    scorer = RecordingScorer([])
    store, _ = reranking_store(monkeypatch, docs, scorer)

    assert store.search("q", 4) == docs
    assert scorer.loaded == []


def test_blank_reranker_keeps_vector_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = pool_of(tmp_path, "a", "b", "c")
    scorer = RecordingScorer([1, 2, 3])
    store, requested = reranking_store(monkeypatch, docs, scorer, RERANKER_MODEL="  ")

    assert store.search("q", 2) == docs[:2]
    assert requested == [2]
    assert scorer.loaded == []


@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_invalid_candidate_budget_is_rejected(value: str) -> None:
    with pytest.raises(ValueError, match="CANDIDATE_K|integers"):
        Config.from_env({"CANDIDATE_K": value})


def test_unavailable_reranker_is_an_explicit_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(model_name: str) -> None:
        raise OSError("not found in cache")

    store, _ = reranking_store(monkeypatch, pool_of(tmp_path, "a", "b"), unavailable)

    with pytest.raises(RuntimeError, match="reranker model 'test/reranker'"):
        store.search("q", 1)


def passage(source: Path, content: str, page: int) -> Document:
    return doc(source, content, page=page)


def test_retain_adjacent_pdf_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    book, other = tmp_path / "bio.pdf", tmp_path / "other.pdf"
    primary = passage(book, "primary", 15)
    secondary = passage(book, "secondary", 16)
    repeated = passage(book, "repeated intro", 15)
    again = passage(book, "repeated again", 16)
    continuation = passage(book, "quaternary", 17)
    weaker = passage(book, "page 17 footer", 17)
    other_book = passage(other, "unrelated", 17)
    pool = [other_book, primary, secondary, repeated, again, continuation, weaker]
    scorer = RecordingScorer([0.1, 0.9, 0.8, 0.7, 0.6, 0.2, 0.3])
    store, _ = reranking_store(monkeypatch, pool, scorer)

    result = store.search("four levels", 4)

    assert result == [primary, secondary, repeated, continuation]


@pytest.mark.parametrize("k", [2, 4])
def test_ranking_is_unchanged_without_room_or_a_continuation(
    k: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    book, other = tmp_path / "bio.pdf", tmp_path / "other.pdf"
    ranked = [
        passage(book, "a", 15),
        passage(book, "b", 20),
        passage(book, "c", 30),
        passage(book, "d", 40),
    ]
    # Another book's page 16 never continues bio.pdf; page 17 does not follow 15.
    pool = ranked + [passage(other, "e", 16), passage(book, "f", 17)]
    if k == 2:
        pool.append(passage(book, "g", 16))
    scorer = RecordingScorer([9 - index for index in range(len(pool))])
    store, _ = reranking_store(monkeypatch, pool, scorer)

    assert store.search("q", k) == ranked[:k]


def answer_with(
    tmp_path: Path, reply: str, question: str = "Что такое белок?"
) -> tuple[dict, list[Document]]:
    documents = pool_of(tmp_path, "first", "second", "third")
    graph = build_graph(FakeStore(documents, []), FakeModel(reply), k=3)
    return graph.invoke({"question": question}), documents


@pytest.mark.parametrize(
    ("reply", "expected", "cited"),
    [
        ("A [3] B [2] A [3]", "A [1] B [2] A [1]", [2, 1]),
        ("Both [3, 1].", "Both [1][2].", [2, 0]),
    ],
)
def test_citations_are_numbered_by_first_use(
    reply: str, expected: str, cited: list[int], tmp_path: Path
) -> None:
    state, docs = answer_with(tmp_path, reply)

    assert state["answer"] == expected
    assert state["documents"] == [docs[index] for index in cited]


@pytest.mark.parametrize(
    "reply",
    [
        "Белок состоит из аминокислот.",
        "INSUFFICIENT_EVIDENCE",
        "INSUFFICIENT_EVIDENCE [1]",
    ],
)
@pytest.mark.parametrize(
    ("question", "phrase"),
    [
        ("Объясни CRISPR-Cas9.", "недостаточно"),
        ("Explain CRISPR-Cas9.", "not contain enough evidence"),
    ],
)
def test_uncited_or_unsupported_answers_abstain_in_the_question_language(
    reply: str, question: str, phrase: str, tmp_path: Path
) -> None:
    state, _ = answer_with(tmp_path, reply, question)

    assert phrase in state["answer"]
    assert reply not in state["answer"]
    assert state["documents"] == []


@pytest.mark.parametrize("reply", ["Claim [4]", "Claim [0]", "Claim [1, 7]"])
def test_unknown_reference_is_rejected(reply: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown reference"):
        answer_with(tmp_path, reply)


def test_prompt_demands_grounded_cited_answers_in_the_question_language(
    tmp_path: Path,
) -> None:
    model = FakeModel()
    build_graph(FakeStore(pool_of(tmp_path, "a"), []), model, k=1).invoke(
        {"question": "q"}
    )

    instructions = model.prompts[0][0].content
    for required in ("language of the question", "terminology", "INSUFFICIENT_EVIDENCE"):
        assert required in instructions


@pytest.mark.parametrize(
    ("reply", "expected", "cited"),
    [
        ("A [1-2], B [3].", "A [1][2], B [3].", [0, 1, 2]),
        ("A [2–3].", "A [1][2].", [1, 2]),
        ("A [3; 1].", "A [1][2].", [2, 0]),
        ("A 【2】.", "A [1].", [1]),
    ],
)
def test_other_marker_forms_point_to_the_same_passages(
    reply: str, expected: str, cited: list[int], tmp_path: Path
) -> None:
    state, docs = answer_with(tmp_path, reply)

    assert state["answer"] == expected
    assert state["documents"] == [docs[index] for index in cited]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("Scores lie in [0, 1] [2].", "Scores lie in [0, 1] [1]."),
        ("Read arr[1, 2] [2].", "Read arr[1, 2] [1]."),
    ],
)
def test_bracketed_numbers_that_are_not_markers_stay(
    reply: str, expected: str, tmp_path: Path
) -> None:
    state, docs = answer_with(tmp_path, reply)

    assert state["answer"] == expected
    assert state["documents"] == [docs[1]]


@pytest.mark.parametrize("reply", ["Claim [2-9]", "Claim [3-1]"])
def test_impossible_range_is_rejected(reply: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown reference"):
        answer_with(tmp_path, reply)
