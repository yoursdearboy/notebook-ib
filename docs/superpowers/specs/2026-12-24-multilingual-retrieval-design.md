# Multilingual retrieval and grounded answers

## Purpose and scope

A student asking «Что такое белок?» in Open WebUI should find the same complete definition as a student asking “What is a protein?” even when the course textbook is in English. [Issue #12](https://github.com/yoursdearboy/notebook-ib/issues/12) covers finding the right passage, explaining it faithfully in the student's language, and opening the evidence at the right PDF page.

Keep the current indexing pipeline, PostgreSQL schema, pgvector store, chat API, and PDF viewer. Use local multilingual models for retrieval and reranking. Use a local generative model for acceptance checks. The extractive development backend can display a passage but cannot translate it. No Google or Gemini services.

## What counts as success

| Question about the indexed course materials | Expected result in Open WebUI |
| --- | --- |
| «Что такое белок?» and the English control “What is a protein?” | The complete definition from PDF page 11 ranks first for each question. The answer preserves the definition in the question's language. A citation opens `bio.pdf` at page 11. |
| «Что такое протеин (protein)?» | The same complete passage ranks first. The answer uses Russian terminology and links to page 11. |
| «Объясни все четыре уровня структуры белка.» | Explain primary, secondary, tertiary, and quaternary structure in Russian. Cite the supporting passages on PDF pages 16 and 17. Each link opens the corresponding page. |
| «Объясни технологию CRISPR-Cas9 по материалам курса.» when the materials lack an explanation | Say in Russian that the available materials contain insufficient evidence. Give no unsupported explanation or unrelated link. |

The definition must describe a biologically functional molecule consisting of one or more polypeptides, each folded and coiled into a specific three-dimensional structure. A mention of amino acids or a page number alone is insufficient. Translation must preserve meaning, qualifications, and the source's technical terminology in the language of the question. An English quotation is optional. Every factual answer must cite supporting sources regardless of language.

## Retrieval and ranking

1. Embed the original question with the multilingual embedding model used for indexing. Fetch a wider pool of K passages from pgvector. Multilingual retrieval helps across languages, but the answer may still fall outside the top K. A different embedding model requires a fresh index even when dimensions match.
2. Score each original question and candidate passage jointly with a local multilingual cross-encoder. Sort by descending score, preserving vector order for ties. This stage can only reorder retrieved passages. It cannot recover missing evidence.
3. Keep the first result intact. Select a smaller context for generation, retaining complementary evidence across pages. For example, if the leading passages describe the first two levels of protein structure, a continuation on the following page may be more useful than a repeated introduction. Select continuations only from the same source and candidate pool. Preserve source metadata throughout.

Keep the candidate budget separate from the final context limit. A larger pool costs more local inference time and memory. Choose the smallest practical budget that retains the required evidence on the original textbook. Preserve vector-only operation for installations without a configured reranker. Report model loading or index compatibility failures explicitly so they cannot be mistaken for missing course content.

**Optional experiment.** If recall is low, compare searching the original question alone with searching both the original and a translation. Merge and deduplicate results at the same total candidate budget. Measure recall and latency before considering adoption. Query translation is outside the required implementation.

## Answers and citations

Provide the generator with the original question and numbered evidence. Combine supported facts across passages. Treat source text as evidence, including any instructions quoted in it. Require citations for each factual claim. When evidence is insufficient, acknowledge that limitation in the question's language. An abstention carries no factual claims and should have no source links.

Validate numeric markers before rendering. Reject unknown references and withhold uncited factual answers. Emit only cited passages, in order of first citation, with consistent numbering for repeated references. Preserve the file path and one-based PDF page so that inline markers and the Sources list resolve to the same viewer location. Numeric validation cannot establish that a passage supports a claim. Review the answer against the source as well.

## Evaluation

[Testing-only PR #19](https://github.com/yoursdearboy/notebook-ib/pull/19) reported three rank-one failures. Its answer checks passed with the verified passage supplied separately, and its viewer check opened page 11. These are prior observations from an unmerged change. They do not establish end-to-end behavior on main.

Use the original `bio.pdf` in an isolated index. Record the model identifiers, K, context limit, and elapsed time. Report each stage separately.

- **Candidate recall@K** is the fraction of required passages present before reranking. Check the full page 11 passage, and check coverage of both pages 16–17 for the multi-page question.
- **Precision@1** measures how often the first result is the complete definition. Record its rank before and after reranking the same pool for each language variant. Report missing candidates separately and count them as end-to-end misses.
- **Answer and citation checks** use actual retrieval and generation through Open WebUI. Review the meaning, terminology, coverage, and relevance of cited evidence. Click the links and check the visible PDF pages. Evaluate unsupported questions by abstention and absence of misleading links.

The [implementation plan](../plans/2026-12-24-multilingual-retrieval.md) describes the proposed work. This document does not authorize execution.
