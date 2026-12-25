# Current-chat context implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Execution requires separate authorization.

**Goal:** Let students refer to the current visible conversation while preserving the original answers and working PDF links.

**Architecture:** Open WebUI selects a verified path. LangGraph restores its exact parent checkpoint from PostgreSQL, resolves the request, and either transforms prior messages, retrieves evidence or asks for clarification.

**Tech Stack:** Python, FastAPI, Open WebUI 0.8.8, LangGraph 1.0.10, LangChain Core 1.8.2, Psycopg 3.3.6, official langgraph-checkpoint-postgres, pytest.

**Spec:** [Approved design recorded for review](../specs/2026-12-25-current-chat-design.md)

## Global constraints

- Only the visible branch of an authenticated user's chat may supply persisted context.
- Preserve meaning, order, mistakes and clickable original citations. Faithful translation performs zero retrieval.
- Keep the existing CLI and independent question flow. Add no monitoring platform, transcript table or citation registry.
- Work from main independently of PR #20. All commands below are for future authorized execution.

## Review focus

- Two tabs regenerate concurrently and finish in reverse order. Each keeps its own parent (2, 5).
- A first-question edit must start empty even when the thread has many checkpoints (2).
- An edited answer retains its original ID but has different text. Reject stale references (1, 2).
- A literal bracketed number in a code sample must survive citation processing (4).
- A title request or cancelled stream arrives after a normal turn. Neither changes the active history (5).

## File map and execution conventions

New modules under notebook/ separate the WebUI boundary (webui_context.py), persistence (checkpoints.py), selection (context.py) and reference handling (transform.py). Existing rag.py owns graph wiring, api.py owns responses and app.py owns integration lifetime. Each task lists its tests. For each automated task run the listed command after writing tests to confirm the intended failure, then repeat after implementation. Require passing assertions and no skipped integration tests before recording a focused commit. Use a disposable RAG_TEST_DATABASE_URL per the README, never a live database.

### 1. Prove the trusted Open WebUI boundary

**Files** — notebook/webui_context.py, notebook/app.py, tests/test_webui_context.py

**Interface** — resolve_turn(request: Request) -> Turn | None. Turn carries user_id, chat_id, response_id, user_message_id, prior_assistant_id (optional), and the ordered verified prefix of IDs, roles and text. None denotes a request outside durable chat.

- [ ] Trace a real send, regenerate, edit, stop, title request and deletion in the pinned app. Inspect Chat.svelte submission, open_webui/main.py metadata, utils/middleware.py path reconstruction and routers/openai.py metadata removal. Record sanitized fixture shapes, including how WebUI represents completion and edits.
- [ ] Add test_regenerate_parent with `assert (turn.user_message_id, turn.prior_assistant_id) == ("U2", "A1")` for both A2 and A2b. In test_untrusted_turn assert `response.status_code == 403` for forged ownership or unrelated parent. In test_edited_prefix assert `edited.prefix != original.prefix` for changed text with the same ID.
- [ ] Run `uv run --group webui pytest tests/test_webui_context.py -q`.
- [ ] Prefer an authenticated in-process integration before metadata stripping. Verify chat ownership and traverse from the submitted parent, never a global current pointer. Keep privileged context off the public API. If crossing HTTP is unavoidable, require server-authenticated transport with an integrity-protected binding to the exact request. Reject spoofable headers. Block durable rollout if neither path can prove ancestry, cancellation and ownership.
- [ ] Repeat tests and commit the boundary independently.

### 2. Establish durable branch selection

**Files** — pyproject.toml, uv.lock, bin/migrate, notebook/checkpoints.py, tests/test_checkpoints.py, tests/test_storage.py

**Interfaces** — setup_checkpoints(database_url: str) -> None, select_parent(saver: PostgresSaver, turn: Turn) -> RunnableConfig, delete_chat(saver: PostgresSaver, user_id: str, chat_id: str) -> None.

- [ ] Add test_branch_restart using real PostgreSQL. Reopen the saver, then assert `selected_ids == ["U1", "A1", "U2", "A2b"]` and `restored_refs == original_refs`. For test_first_edit assert `root_messages == []`. For test_changed_answer assert `stale_refs_used is False`. Test reversed sibling completion, absent and duplicate metadata matches, distinct users, deletion and repeated migration.
- [ ] Run `uv run pytest tests/test_checkpoints.py tests/test_storage.py -q`.
- [ ] Resolve a compatible official saver package without unrelated upgrades. Convert the SQLAlchemy URL to Psycopg connection parameters. Run saver.setup() during migration with autocommit. Keep index resets independent from checkpoint deletion.
- [ ] Use a collision-free encoding of the verified user/chat pair for thread_id. Create a single explicit empty root under a per-thread initialization lock. Prove the root can accept new input without resuming pending work. Filter native history by response ID within the thread and root namespace. Require a completed final state, matching message, content and full ancestry. Never substitute the newest checkpoint.
- [ ] Exercise durability="exit" with successful, cancelled and failed invocations. Check terminal status separately from persistence. If exit mode loses required lineage, use native per-step persistence and filter intermediates. Recover verified prefixes from the common ancestor only when provenance is available. Otherwise return a typed recovery error.
- [ ] Repeat tests and commit migration and checkpoint selection together.

### 3. Resolve context before retrieval

**Files** — notebook/context.py, notebook/rag.py, tests/test_context.py, tests/test_rag.py

**Interfaces** — resolve_request(model: BaseChatModel, messages: list[BaseMessage]) -> Decision. Decision contains route (transform, retrieve, clarify), selected_ids in conversation order and an optional standalone query or clarification.

- [ ] Add test_first_after_trimming with `assert decision.selected_ids == ["A1"]` after enough distractors to exceed the prompt window. In test_protein_followup assert `decision.route == "retrieve"` and `"protein" in decision.query.lower()` using a controlled model. Test ambiguous, empty, all and explicit correction requests. For invented IDs assert `attempts == 2` and `decision.route == "clarify"`.
- [ ] Run `uv run pytest tests/test_context.py tests/test_rag.py -q`.
- [ ] Extend RagState with add_messages and stable WebUI IDs, per-answer references and a per-turn decision. Resolve ordinals over eligible answers before trim_messages. Use validated structured model output for intent and topic, with schema-validated JSON if the configured provider lacks native structured output. Reject IDs outside the prefix. Keep original history intact and reset transient fields every turn.
- [ ] Repeat tests and commit the resolver.

### 4. Preserve source associations across transformations

**Files** — notebook/transform.py, notebook/rag.py, tests/test_transform.py, tests/test_asset_citations.py

**Interface** — transform_answers(model: BaseChatModel, request: str, selected: list[AIMessage], references: dict[str, list[Reference]]) -> tuple[str, list[Reference]].

- [ ] Add test_colliding_markers asserting `markers == [1, 2]` and `destinations == [("Proteins.pdf", 12), ("Genetics.pdf", 37)]`. Test repeated markers, literal code `[42]`, missing references, swapped placeholders, a second translation, ordered batches and a deliberate factual error. Assert `retrieval_calls == 0` and `attempts == 2` on repeated invalid output.
- [ ] Run `uv run pytest tests/test_transform.py tests/test_asset_citations.py -q`.
- [ ] Protect recognized citation occurrences per answer, preserving literal text. Validate occurrence identity and placement within each answer before assigning output numbers in first-use order by original answer ID and local number. Preserve source records and excerpts. Reject unknown markers and missing links. Retry malformed output once. Batch complete answers, retaining one global numbering map. Explain any size limit before presenting an incomplete result.
- [ ] Repeat tests and commit reference handling.

### 5. Integrate graph, response delivery and lifecycle

**Files** — notebook/rag.py, notebook/api.py, notebook/app.py, notebook/webui_context.py, notebook/checkpoints.py, tests/test_api.py, tests/test_app.py, tests/test_rag.py, tests/test_checkpoints.py

**Interfaces** — extend build_graph(store, model, k, *, checkpointer=None) -> CompiledStateGraph. Add run_turn(graph: CompiledStateGraph, turn: Turn, question: str) -> RagState. Reuse build_references, _source_event and _stream.

- [ ] Add test_route_counts with `assert calls == {"translate": 0, "clarify": 0, "elaborate": 1}`. In test_retry_response assert `answer_ids.count("A2") == 1`. For cancellation, title generation and failed saves assert `eligible_ids == before`. Verify out-of-order concurrent siblings, duplicate delivery, stale checkpoints, DB failure, committed-but-undelivered responses, deleted chats and unchanged CLI behavior.
- [ ] Run `uv run --group webui pytest tests/test_api.py tests/test_app.py tests/test_rag.py tests/test_checkpoints.py tests/test_cli.py -q`.
- [ ] Open and close the saver with application lifespan. Keep the existing independent graph for CLI and unaffiliated single questions. Use conditional edges for trusted turns. Send resolved queries to retrieval, original selected messages to transformation and clarification directly to the response. Persist validated final answer and its references under response_id before sending success. Use those references for source events.
- [ ] Serialize duplicate response IDs with a PostgreSQL advisory lock and recheck completion before generating. Reuse only matching results. Require visible completed content before accepting a saved response as a parent. Exclude stopped partial text and auxiliary tasks. Coordinate deletion with active writers, recheck authorization and invoke delete_thread after confirmed deletion. Verify retries cannot resurrect deleted chats.
- [ ] Distinguish no prior answer, unavailable history, ambiguous reference, validation failure and database outage. Return safe actionable messages. Never expose raw exceptions or other chats.
- [ ] Repeat tests and commit the integrated flow.

### 6. Verify through Open WebUI

**Files** — README.md, docs/current-chat-acceptance.md. Record exact model, build, scenario outcomes and sanitized evidence.

- [ ] Run `uv sync --group webui`, `docker compose up -d --wait`, `uv run bin/migrate`, `uv run bin/frontend .open-webui/frontend` and `uv run bin/serve` in an isolated setup. Use a generation-capable model and configured PDF viewer. Index two known PDFs with `uv run python -m notebook index ./documents` in another terminal. Open http://localhost:8000 and select Bioinformatics Institute.
- [ ] Ask “What is a protein?” then “What is a nucleotide?” in English. Send “Напиши ответы на все вопросы выше на русском”. Compare both original answers in order and click every inline and Sources link to verify actual pages. Confirm zero retrieval with a test-only call counter. Repeat with a controlled mistake and request correction separately.
- [ ] From the protein response send “Объясни это подробнее на русском”. Require an expanded course-grounded protein explanation. From the two-answer branch send “Переведи первый ответ на русский”. Require only the protein answer.
- [ ] In an empty chat send “Переведи предыдущий ответ на русский”. Require explicit absence. In another new chat send “Объясни подробнее то, что мы обсуждали”. Require a request for the topic or answer with no leaked context.
- [ ] Switch regenerated branches, edit the first question, restart the backend and retranslate. Verify original PDF pages on each path. Exercise two accounts, duplicate tabs, cancellation, deletion, long history and a database interruption. Record failures or blocked checks individually.
- [ ] Run `uv run --group webui pytest -q` against disposable PostgreSQL. Require a green suite and passing browser evidence. Update README setup and latest-question description. Commit documentation after verification.
