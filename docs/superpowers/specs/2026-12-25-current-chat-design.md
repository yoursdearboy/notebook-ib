# Current-chat context for Notebook IB

[Issue 13](https://github.com/yoursdearboy/notebook-ib/issues/13) · [Acceptance scenarios](https://github.com/yoursdearboy/notebook-ib/issues/13#issuecomment-7323191083) · Baseline 7af18fb

Students can refer to any earlier visible answer without repeating the topic. The assistant must distinguish revisiting its own words from consulting course evidence. A faithful translation preserves the original meaning, order, qualifications, mistakes and clickable citations. Only an explicit correction request authorizes correcting the earlier answer.

## Ownership and continuity

Open WebUI 0.8.8 authenticates the student and selects the visible ancestry. LangGraph PostgresSaver owns durable backend context. Use the existing PostgreSQL deployment, native checkpoint metadata and message reducers. Avoid a second transcript table, separate citation registry and new monitoring dependencies.

Bind each thread to the verified user and chat. Resolve the incoming assistant response ID, its parent user message and the preceding assistant on that exact path. Verify ownership and ancestry server-side. The normal OpenAI proxy omits these message identifiers. Never authorize from caller-supplied headers or use the latest checkpoint as a fallback.

Resume the completed checkpoint corresponding to the preceding visible answer. Regeneration and user edits fork from before the affected question. First-turn edits start from an explicit empty root. Switching branches restores that branch, including after a restart. Validate the visible prefix against saved identities and content. For edits or older chats, recover only verified history from the last common ancestor. If content or reference provenance cannot be established, explain what is unavailable.

Only validated completed replies matching the visible message can become ancestors. Duplicate requests must not append twice. Concurrent alternatives must stay independent. Interrupted, failed and auxiliary requests cannot become ancestors. Confirmed chat deletion removes its thread, including all branches.

## Reasoning and references

Persist ordered LangChain messages with stable IDs and original source records keyed by assistant ID and local citation number. Keep retrieval results and route decisions isolated to each invocation. Resolve first, previous and all against complete active history before trimming model input. Bound ordinary prompts with LangChain message utilities. Batch long transformations in order and disclose unsupported sizes without silent omissions.

Use a validated structured decision and conditional edges. Transform selected answers without retrieval. For elaboration or explicit verification, resolve a standalone question from the conversation and ground new claims in retrieved evidence. Clarify missing or ambiguous references without guessing. Retry invalid model selections once before asking for clarification.

Protect citation occurrences during transformation and validate each answer independently. Remap collisions deterministically, emit existing source events and save the new association for subsequent transformations. Preserve the original document, page and excerpt. Never replace missing evidence by a similar search result. Retry malformed citation output once, then explain the failure.

Distinguish empty history from denied access, unavailable persistence and incomplete recovery. Do not expose another student's data or internal exception details. Preserve independent CLI and single-question behavior.

## Acceptance

Use the Bioinformatics Institute model in Open WebUI. Translate two English answers into Russian in order with original links and zero retrieval. Expand a protein explanation in Russian with course evidence. Select the first protein answer after a nucleotide answer. In an empty chat explain that there is no previous answer. When history exists only elsewhere ask for the topic or prior answer without revealing that history.

Also verify deliberate errors and explicit corrections, conflicting citation numbers, repeated transformations, long histories, edit and regeneration branches, restarts, cancellation, concurrent requests, deletion and isolation across users and chats. Use deterministic graph tests, disposable PostgreSQL and real browser checks. Inspect inline and Sources clicks at the destination page. Report any unverified behavior separately.
