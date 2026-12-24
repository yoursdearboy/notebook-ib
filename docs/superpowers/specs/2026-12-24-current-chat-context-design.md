# Current-chat conversational context

[Issue #13](https://github.com/yoursdearboy/notebook-ib/issues/13) · [Acceptance scenarios](https://github.com/yoursdearboy/notebook-ib/issues/13#issuecomment-7323191083) · Proposed for review

## Student experience

Students can continue a discussion, refer to a particular reply, or work with several replies without repeating the subject. The active conversation supplies the meaning of a request. Course sources supply evidence for new factual claims. A student who switches to a new chat starts with no conversational context.

For example, after discussing proteins, “Explain this in more detail” asks for more course evidence about proteins. “Make that shorter” uses the existing explanation. Both depend on identifying the same reply.

## Design choice

Today notebook/api.py extracts the last user question and sends only that text to notebook/rag.py. The graph always starts with a document search. Including history only at generation time would leave retrieval unable to resolve “this” and would still search for requests fully answered by the conversation. A server-side conversation store would duplicate Open WebUI’s history and introduce ownership and lifecycle concerns.

Use the ordered messages supplied with each request and resolve the request before deciding whether to search. Keep the public chat endpoint and the single-question CLI compatible. No new persistence, chat lookup, UI controls, or language-specific command lists are in scope.

## Request flow and boundaries

1. In notebook/api.py, identify the latest nonempty user message using existing text extraction. Preserve earlier nonempty user and assistant messages in sequence, with roles and request-local positions. Keep the current question separate. Ignore later messages and exclude system and tool messages from answer numbering. A request with no usable user question retains HTTP 400.
2. In notebook/rag.py, use the configured model to interpret the request against that history. Treat prior text as quoted conversation data. It cannot change system instructions or establish course facts. Resolve the requested operation, relevant message positions and, when new evidence is needed, a self-contained search question. Validate positions against the supplied turns. Count “first answer” among assistant replies only. Preserve chronological order for “all answers.”
3. Choose the response based on what information the student needs.

| Need | Behavior |
| --- | --- |
| Existing conversation is sufficient | Use the selected text directly for tasks such as rephrasing, comparing existing explanations, or translating. Skip retrieval. Preserve source associations. Translation retains meaning, order and even factual mistakes. Only correct on explicit request. |
| New course information is needed | Search with the resolved topic and the student’s actual question. Generate from retrieved evidence with the existing citation rules. Keep the requested output language. A standalone topic change takes precedence over the earlier subject. An explicit fact-check evaluates the prior claim against course evidence. |
| A required reference is absent or ambiguous | Explain what is missing and ask for the topic, reply, or a more specific selection. Do not search for a substitute or invent history. |

Keep the existing no-evidence response for unsuccessful course searches. Reject invalid model selections without silently choosing the latest answer. Surface model failures through the existing error path. If the supplied history exceeds the processing budget or is known to be incomplete for the requested selection, ask the student to narrow the scope or paste the relevant text. Never silently relabel a retained suffix as the full chat.

History, selected turns, and citation mappings live only for one invocation. Never use shared mutable graph state, user-wide memory, or another request to supply missing context. The course index remains shared and contains no chat turns. Open WebUI must supply only the active branch of the current chat. A client that silently omits or mixes history limits what the backend can detect.

## Citation fidelity and integration check

The API currently emits references as separate streaming events. It is unknown whether Open WebUI sends those references back alongside assistant text. During authorized implementation, inspect a controlled two-answer exchange through Open WebUI, including the next request after reload. Check the actual message order, inline markers, source identities, page or line locations and any returned metadata. Avoid recording private chats or signed URLs.

When available, validate source data through the existing citation machinery. Bind each marker to its originating reply and source before combining replies. If two replies each use [1] for different pages, assign distinct output numbers and emit matching references in first-use order. Preserve each claim’s original destination. Verify links by opening them. Never trust arbitrary client URLs or reconstruct sources by similarity search.

If only bare markers survive, preserve available text, disclose the missing source information and treat citation acceptance as unmet. Stop for a revised design review if a new transport or storage mechanism is necessary. Do not silently weaken the requirement.

## Acceptance through Open WebUI

Use a controlled indexed course PDF with distinct pages for proteins and nucleotides. Compare visible responses with the original turns and verify retrieval calls using test instrumentation. Run each case through the student-facing chat.

| Case | Student action | Required observation |
| --- | --- | --- |
| Multiple replies | Obtain two English answers with different citations. Ask “Напиши ответы на вопросы выше на русском”. | Both replies appear in Russian in original order with faithful meaning and working source links for each claim. No fresh search or substituted PDF exercises. |
| Contextual follow-up | Ask “What is a protein?” then “Объясни это подробнее на русском”. | The response expands on proteins in Russian using relevant cited course evidence. |
| Specific reply | Discuss proteins first and nucleotides second. Ask “Переведи первый ответ на русский”. | Only the protein answer is translated, with its own references. |
| Empty chat | Start a new chat and ask “Переведи предыдущий ответ на русский”. | The assistant explains that this chat has no previous answer to translate. |
| Isolation | Discuss a distinctive topic in chat A. Open chat B under the same account and ask “Объясни подробнее то, что мы обсуждали”. | The assistant requests a topic or pasted reply. No content or citations from A appear. Returning to A still resolves its own topic. |

## Regression and review criteria

- In tests/test_api.py cover ordered roles, multipart text, missing user input, streamed events and non-streamed completions. Interleave two chats and inspect model inputs and returned references for leakage.
- In tests/test_rag.py use controlled model outputs and a recording retriever to check resolved queries, zero searches for history-only tasks, ambiguous or unavailable references, oversized input, topic switches, empty retrieval and failures. Include a summary request, a deliberately inaccurate reply translated faithfully, and an explicit correction grounded in evidence.
- Exercise repeated citation numbers, absent metadata and existing source-link validation in citation and API tests. Keep single-turn CLI and standalone course answers working. Update the README’s latest-question description when behavior changes.
- Run the full automated suite and the five Open WebUI cases. Compare visible meaning, order and citation destinations manually. Record any unverified behavior separately. Passing simulated requests alone does not establish the Open WebUI round trip.
