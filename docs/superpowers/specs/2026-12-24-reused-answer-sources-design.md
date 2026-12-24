# Source links on reused answers

Date: 2026-12-24 · Status: draft, awaiting approval · Follows the [current-chat context design](https://github.com/yoursdearboy/notebook-ib/pull/20) for [issue #13](https://github.com/yoursdearboy/notebook-ib/issues/13)

## Goal

When a student asks to translate or shorten earlier answers, each citation in the
result opens the same page as in the original answer. Today the numbers survive
but the links do not, and a note says so.

## Why the links are lost

Our API sends sources to Open WebUI as separate events. Open WebUI stores and
shows them, but sends back only the role and text of earlier messages. Checked in
Open WebUI 0.8.8, also after a reload and after regenerating an answer. A bare
`[1]` does not identify a page.

The rest exists: `bind_sources` in `notebook/rag.py` renumbers citations from
several answers once it has their documents. Only `_turn_documents` in
`notebook/api.py` is missing its data; it always returns nothing.

## Requirements

- A link is either the original destination or absent. Never guess one by
  searching again or by taking the most recent match.
- Never trust sources, paths or URLs supplied by the client.
- Work after reload, on regenerated branches and in temporary chats.
- Nothing from one chat reaches another.

Out of scope: links for answers written before this ships, the CLI, and changes
to how citations look.

## Approaches

| | A. Record sources in our database | B. Hide a signed token in the answer | C. Read Open WebUI's stored chat |
| --- | --- | --- | --- |
| How | Save each answer's sources under a hash of the question and answer; look them up when the answer comes back | Append an invisible signed list of sources to the answer text | Have Open WebUI send the chat ID, then load the chat from its database |
| New storage | One table | None | None |
| Temporary chats | Work | Work | Fail: they are never stored |
| Student edits the answer | Links drop, note shown | Links stay on changed text | Links stay on changed text |
| Trust | Our own record | Signature | Weak: users can rewrite their stored chats through the API, sources included |
| Main cost | A table that grows | The token travels with copied, exported and read-aloud text, and may show while streaming (not tested) | Depends on Open WebUI internals; the setting that sends the chat ID also sends names and emails to every connected model provider |

**Recommended: A.** It is the only one that needs nothing from Open WebUI beyond
the text it already returns, and its failure mode is a missing link, not a wrong
one. It does reverse the earlier "no new persistence" constraint, which is the
main thing to approve here. B is the fallback if a table is unacceptable.

## Design

### Record

A new table in the RAG database, created by `bin/migrate`:

| Column | Content |
| --- | --- |
| `key` (primary key) | SHA-256 of the question and answer, each trimmed, encoded as a JSON pair |
| `documents` (JSONB, nullable) | The answer's documents in citation order: text and metadata (source path, page or lines, title) |
| `created_at` | Time of writing |

No question or answer text, chat ID or user ID is stored. The document text is
course material already in the index.

### Write

After the graph returns and before the reply is sent, the API saves a record if
the answer contains a citation and has documents. This includes reworked answers,
so a translation can itself be shortened with its links intact. Clarifications
and errors are not saved.

If the key exists with different documents, for example after re-indexing,
`documents` becomes null and stays null. The two answers cannot be told apart, so
neither gets links when reused.

### Read

For each earlier answer, the API computes the key from that answer and the user
message before it, and loads all keys in one query. The result fills the existing
`sources` field of the graph state; `_turn_documents` is replaced by this lookup.
Links are signed again by `asset_embed_url`, so a file that has since been
removed or lies outside the assets folder gets no link.

If any selected citation has no record, the current behavior stays: the text is
reworked, no links are sent, and the note is shown.

### Failures

A failed write or lookup, or a missing table, is logged and never blocks an
answer. The effect is the note instead of links.

### Isolation

A lookup needs the exact question and answer text, and returns only course pages.
Someone who pastes another student's exact exchange gets the links that belong to
that answer, and learns nothing else about the other chat.

## Known limits

- Editing either the question or the answer in Open WebUI drops the links.
- If a PDF is replaced under the same name, a link opens the cited page number in
  the new file. Links under original answers already behave this way.
- `bin/migrate --fresh` keeps the records, since they do not depend on the index.
- Upgrading requires running `bin/migrate` once.

## Testing

- **First step, before building the rest:** log a hash of each answer as sent and
  as returned through Open WebUI, covering Markdown, Cyrillic, formulas, code
  blocks and long answers. In the earlier acceptance run all 9 returned replies
  equalled the text Open WebUI had stored, but they were not compared with what we
  sent. If they differ in a way trimming does not fix, stop and revisit B.
- **Automated:** two answers citing `[1]` for different pages; reworking a
  reworked answer; edited text; conflicting documents; missing table; client
  fields named like sources; two overlapping chats.
- **In Open WebUI:** translate two answers, reload, click every citation and
  check the page. Repeat in a temporary chat and on a regenerated branch.

## Open question

How long should records be kept? With the default settings a record holds up to
four passages of about 1,000 characters, so roughly 5 KB, or 5 MB per 1,000
answers. The draft keeps them indefinitely, because students may return to old
chats. Deleting them after a set time would drop links on older chats.
