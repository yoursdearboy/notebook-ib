# Multilingual retrieval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Answer the four scenarios in issue #12 from the English course PDF with faithful terminology and working page citations.

**Architecture:** Separate pgvector candidate retrieval from local cross-encoder scoring inside the existing search path. Pass a smaller set of supporting passages to the existing graph and keep the answer markers aligned with the Open WebUI source events.

**Tech Stack:** Python 3.14, LangChain, LangGraph, sentence-transformers, PostgreSQL with pgvector, FastAPI, Open WebUI, pytest, uv.

**Spec:** [docs/superpowers/specs/2026-12-24-multilingual-retrieval-design.md](../specs/2026-12-24-multilingual-retrieval-design.md)

## Global Constraints

- Keep the current indexing pipeline, PostgreSQL schema, pgvector store, chat API, and PDF viewer.
- Use local multilingual models for retrieval and reranking. Use a local generative model for acceptance checks. No Google or Gemini services.
- Every factual answer must cite supporting sources regardless of language. Preserve the meaning and technical terms of the source.
- Keep query translation optional and outside these tasks. Keep the original PDF, model weights, and credentials outside Git.
- Treat PR #19 as prior evidence. Start from main and check which tests exist before adapting any of its fixtures.

## Review Focus

- A small collection may return fewer than K passages. Score only available candidates.
- Tied scores must retain vector order and stable source identities.
- Two PDFs can share page numbers. A continuation must come from the same file.
- Repeated or out-of-order markers must open the intended passage every time.
- An unavailable model must surface a configuration or runtime error, never a claim that the source lacks an answer.

---

## File map

- `notebook/config.py` and `.env.example` define the two search budgets and local model selection.
- `notebook/rag.py` owns candidate selection, ranking, prompt construction, and marker validation.
- `notebook/api.py` and `notebook/cli.py` consume the graph's ordered references. Reuse the existing viewer and signed asset routes.
- `tests/test_rag.py` and `tests/test_api.py` cover deterministic behavior. Create `tests/test_multilingual.py` for opt-in checks against the original PDF. Document local setup in `README.md`.

### Task 1: Separate candidate recall from final ranking

**Files:** Modify `notebook/config.py`, `notebook/rag.py`, `.env.example`, and `tests/test_rag.py`.

**Interfaces:** Consume `Config.from_env()` and the existing pgvector similarity search. Add `IndexStore.candidates(question: str, k: int) -> list[Document]`. Preserve `IndexStore.search(question: str, k: int) -> list[Document]` as the graph's entry point.

- [ ] Write `test_candidate_pool_and_joint_ranking` with three documents and a recording scorer. Pin the original question, the wider budget, and a tie.

  ```python
  assert requested_k == 40
  assert pairs == [(question, doc.page_content) for doc in docs]
  assert ranked == [docs[1], docs[0]]  # scores 0.1, 0.9, 0.1 and k=2
  ```

- [ ] Add cases for an empty pool, a single candidate, a blank model setting, invalid budgets, and an unavailable model. Assert no scorer call for zero or one candidate, unchanged vector order when disabled, and explicit errors for invalid settings or loading failures.
- [ ] Run `uv run pytest tests/test_rag.py -k 'candidate or rerank' -v`. Expect failure because the current store sends only the final limit to pgvector.
- [ ] Add `RERANKER_MODEL` (blank disables scoring) and positive `CANDIDATE_K` (start at 40). Keep `RETRIEVAL_K=4`. Fetch `max(candidate_k, k)` when enabled. Reuse a lazily loaded local `sentence_transformers.CrossEncoder`, score original question–passage pairs in batches, and sort stably. Start with `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` as a candidate to evaluate.
- [ ] Run `uv run pytest tests/test_rag.py -v`. Expect all search and graph tests to pass.
- [ ] Commit the four files with `feat: separate candidate retrieval and local reranking`.

### Task 2: Preserve complementary PDF evidence

**Files:** Modify `notebook/rag.py` and `tests/test_rag.py`.

**Interfaces:** Consume the ordered vector candidates and cross-encoder results from Task 1. Add `_retain_continuation(selected: list[Document], candidates: list[Document]) -> list[Document]` before returning the final context.

- [ ] Write `test_retain_adjacent_pdf_evidence` with two leading matches on pages 15 and 16, repeated context below them, and a relevant page 17 lower in the pool. Include a higher vector match on page 17 of a different book.

  ```python
  assert result[:2] == ranked[:2]
  assert len(result) == 4
  assert continuation in result and other_book not in result
  assert all(doc in candidates for doc in result)
  ```

- [ ] Run `uv run pytest tests/test_rag.py -k adjacent -v`. Expect the page 17 assertion to fail under plain truncation.
- [ ] Preserve the leading two results. When at least three slots are available, reserve at most the last slot for a missing following page of a leading match. Choose its strongest vector match from the same source. Leave the selection unchanged if no continuation qualifies.
- [ ] Run `uv run pytest tests/test_rag.py -v`. Expect the continuation case and the original ranking cases to pass.
- [ ] Commit both files with `feat: retain adjacent evidence from the candidate pool`.

### Task 3: Align grounded answers and citations

**Files:** Modify `notebook/rag.py`, `tests/test_rag.py`, and `tests/test_api.py`. Check existing consumers in `notebook/api.py` and `notebook/cli.py`.

**Interfaces:** Consume `build_graph(store, model, k)`. Add `_cited_answer(question: str, answer: str, documents: list[Document]) -> RagState` returning the final answer and its ordered documents. Keep `build_references(documents)` and the streaming event format unchanged.

- [ ] Write `test_citation_order_and_abstention` with a model response citing the third, second, and third documents. Include missing citations, out-of-range markers, and insufficient evidence.

  ```python
  assert state["answer"] == "A [1] B [2] A [1]"
  assert state["documents"] == [docs[2], docs[1]]
  assert "недостаточно" in abstention["answer"].lower()
  assert abstention["documents"] == []
  ```

- [ ] Add `test_streamed_citation_pages` using `POST /v1/chat/completions` with `stream=true`. Assert that source events follow first citation order, reuse the correct file and page, and are absent on abstention.
- [ ] Run `uv run pytest tests/test_rag.py tests/test_api.py -v`. Expect failures from unfiltered references and uncited factual output.
- [ ] Update the prompt to require the question's language, full meaning, technical terminology, coverage across passages, and per-claim markers. Use `INSUFFICIENT_EVIDENCE` for unsupported answers. Render an appropriate localized abstention for that signal or uncited text. Reject unknown numeric markers. Renumber valid references by first use and return only cited documents.
- [ ] Run `uv run pytest tests/test_rag.py tests/test_api.py tests/test_cli.py tests/test_asset_citations.py -v`. Expect consistent markers and no unrelated links across both consumers.
- [ ] Commit the graph and coverage changes with `feat: align translated answers with cited evidence`.

### Task 4: Verify the four scenarios through the user entry point

**Files:** Create `tests/test_multilingual.py` and update `README.md`.

**Interfaces:** Use Tasks 1–3 through `IndexStore.candidates`, `IndexStore.search`, and the streaming chat endpoint. Use the existing `bin/serve` app for the browser check.

- [ ] Create an opt-in fixture gated by `ISSUE12_ACCEPTANCE=1`. Verify the original `bio.pdf` against PR #19's SHA-256, `47c272738c1955d3b8ea36a927a32e509292fad482582395bf55398aeee615ed`. Use a dedicated database, local multilingual embeddings with matching dimensions, the configured reranker, and local Qwen3. Index only this PDF using the README workflow.
- [ ] Parameterize `test_candidate_recall` and `test_rank_one` over the three definition questions in the spec. Match the entire normalized definition on page 11. Record its original rank and the new rank separately. Check that both structure pages occur in the pool.
- [ ] Add `test_definition_answer_and_citation`, `test_structure_answer_and_citations`, and `test_missing_evidence` using actual streamed answers. Assert the language, concepts from the spec, and the pages behind cited markers.

  ```python
  assert complete_definition(ranked[0])
  assert 11 in definition_pages
  assert {16, 17} <= structure_pages
  assert "недостаточно" in missing_answer.lower() and not missing_pages
  ```

- [ ] Run `ISSUE12_ACCEPTANCE=1 uv run pytest tests/test_multilingual.py -sv` against the vector-only baseline. Record which stage misses each expectation. Keep retrieval measurements independent of generation.
- [ ] Enable local reranking and repeat the same command against the same index. Expect every case to pass. Tune the candidate budget for recall and the scorer or context selection for ranking failures. Record time and memory. Document the selected settings, costs, and reproduction commands in the README.
- [ ] Run `uv run bin/serve` after the README setup. Ask every question in a new Open WebUI chat. Compare each answer to the original text, click inline and Sources links, and verify the visible PDF pages. Confirm the unsupported question produces no invented answer or source. Record any step that could not be verified.
- [ ] Run `uv run pytest -q` with the dedicated test database configured. Expect no failures. Report skipped checks separately.
- [ ] Commit the acceptance checks and documentation with `test: cover multilingual retrieval and PDF citations`.
