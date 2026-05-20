# ClarifiGraph — Knowledge Graph Extraction from Stories

## Old Approach & Why We Moved On

We initially used `SimpleKGPipeline` (from `neo4j-graphrag`) backed by the Gemini API. It follows a two-step process: first an LLM extracts a schema of entity and relation types from the text, then a second pass extracts nodes and edges constrained to that schema. This design is built for high-precision, highly-constrained KG construction — it trades recall and coverage for structural reliability.

That works well for structured documents but is a poor fit for our goal: Open Information Extraction from small to medium-length stories. Stories have no predefined schema, and enforcing one caused the pipeline to miss large portions of the narrative. On top of that, the Gemini integration produced inconsistent node naming (some nodes were assigned numeric IDs, field names were unpredictable), making reliable extraction from Neo4j difficult. We dropped it entirely.

## New Approach

The new pipeline performs direct OIE: every sentence in the story is extracted as (subject, predicate, object) triples without any schema step. These triples become nodes and directed edges in Neo4j.

**Pipeline phases (all toggleable except extraction):**

| Phase | What it does |
|---|---|
| 0 — Coreference Resolution | Rewrites pronouns to entity names before chunking, so "he" becomes "Father" before the text is split |
| 1 — Triple Extraction | Chunks the resolved text and sends each chunk to the LLM, returning JSON triples in `UPPER_SNAKE_CASE` predicate format |
| 2 — Entity Resolution | Uses S-BERT similarity + pairwise LLM verification to merge duplicate entity nodes (e.g. "AI" and "Artificial Intelligence") |
| 3 — Relation Canonicalization | Uses S-BERT + LLM to merge semantically equivalent relation types (e.g. `MOVED_TO` and `RELOCATED_TO` → one canonical label) |
| 4 — Canonical Labeling | Assigns role-based labels to entities (e.g. "Narrator", "Father") for readability |

**Key design decisions:**
- Coreference resolution runs on the full text *before* chunking — resolving pronouns after splitting means cross-sentence references get lost
- Entity and relation resolution both use pairwise LLM verification with graph context, not greedy clustering — V1 was merging entities/relations it shouldn't have
- Three separate Groq models are used: heavy for extraction, light for verification, medium for labeling — matched to task complexity and API rate limits
- Predicates/Relations are enforced to 1–3 words in `UPPER_SNAKE_CASE`; subject must always be the agent (no passive direction)
- Each post-processing phase has a toggle (`run_coref`, `run_entity_resolution`, `run_relation_canonicalization`, `run_canonical_labeling`) — useful for debugging and comparison

## What Works

- Pipeline runs end-to-end through all 5 phases
- All phase toggles function correctly
- Paragraph-level splitting in coreference resolution corrected from `\n` to `\n\n`
- Bidirectional dedup removed — it was incorrectly treating directional facts like `(A, INVADED, B)` and `(B, INVADED, A)` as duplicates
- Entity and relation resolvers upgraded to V2: pairwise LLM verification with negation guards and antonym-pair blocking

## Pending Work

- **5-story manual run** — run the pipeline on 5 sampled stories, observe the KG in Neo4j, identify what is extracting correctly and what isn't
- **Coref quality validation** — verify that pronoun replacement is actually improving triple quality and not introducing errors
- **50-story batch run** — once 5-story observations are clean, scale up and verify adjacency lists for a sample
- **Cross-chunk context loss** — when a story is split into chunks for coref resolution, entities introduced in chunk N are not available to chunk N+1; needs a context-carry mechanism
