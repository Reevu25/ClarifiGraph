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

- Pipeline runs end-to-end through all 4 phases (canonical labeling removed after evaluation — see below)
- All phase toggles function correctly
- Paragraph-level splitting in coreference resolution corrected from `\n` to `\n\n`
- Bidirectional dedup removed — it was incorrectly treating directional facts like `(A, INVADED, B)` and `(B, INVADED, A)` as duplicates
- Coreference resolution validated across 10 stories; hybrid spaCy+LLM approach selected (5 wins vs LLM-only 4 wins, 1 tie)
- Entity and relation resolvers upgraded to V3: single batch LLM call per story instead of one call per candidate pair — ~90% fewer API calls
- String normalization before embedding now catches name variants ("John F. Kennedy" ↔ "John Kennedy") that were previously too far apart in embedding space to be candidates
- `CREATE` → `MERGE` in Cypher queries eliminated silent duplicate nodes and relations on re-runs
- **Successfully generated 20 knowledge graphs** using the LLM coref + V3 resolver pipeline

## Pending Work

- **50-story batch run** — 20 stories completed; 30 remaining; verify adjacency lists for consistency across the full set
- **Cross-chunk context loss** — entities introduced in chunk N are not available to chunk N+1; needs a context-carry mechanism

## Future Work

**Near-term**
- Complete the 50-story batch run; save adjacency lists per story index for downstream analysis
- Context-carry across chunks: pass the last-N resolved entities from chunk N as a context header to chunk N+1

**Open research directions**

The next meaningful improvements require understanding how the broader community has solved these problems. Four areas are worth studying:

- **OpenIE extraction methods** — Stanford OpenIE (Angeli et al. 2015), ClausIE, and MinIE each handle the boundary between relational and attribute sentences differently. MinIE specifically targets over-specific extractions like `WAS_NINE → years_old` and minimizes them. The goal is to find the right prompting strategy to get LLM-extracted triples closer to MinIE-style minimal, clean SPO.

- **N-ary relation modeling** — Age, dates, and quantities are classic cases where pure SPO triples break down. Wikidata uses statement-node reification; DBpedia uses direct properties. The decision of whether to model these as node properties, reified triples, or filtered-out metadata needs to be made before scaling up.

- **Better entity and relation resolution** — The current LLM verifier applies general world knowledge rather than story-specific judgment. Injecting more story context into the verification prompt, or using a two-pass approach (similarity filter → story-specific judge), could improve precision significantly.

- **Triple-level coreference** (REBEL 2021, SPIRE 2022) — Rather than rewriting the text, run coref to get cluster IDs for every mention span, extract triples on the *original* text, and substitute the cluster canonical into the triple itself. This eliminates grammar artifacts entirely and is the approach recommended by recent IE literature.

---

## What We Achieved This Week

### Coreference Resolution

We evaluated three approaches before settling on the current one. The first — asking an LLM to rewrite the full story with pronouns replaced — was simple but fragile: Groq would truncate outputs on longer stories, and occasionally the model would hallucinate entities that weren't in the original text. The second used FastCoref (LingMessCoref), a 90M-parameter neural model that detects coreference clusters as span indices. The code-driven replacement worked, but produced overly long canonical phrases and required pinning `transformers==4.38.0`, which broke unrelated imports elsewhere.

The final approach is a hybrid: **spaCy identifies pronoun spans** (with PRP vs PRP$ disambiguation for possessives), the **LLM fills in a small JSON mapping** `{"PRON_1": "Father", ...}`, and the **code applies replacements right-to-left** (so earlier span indices stay valid). This is conservative by design — if fewer than 30% of pronouns in a passage resolve confidently, the original text is returned unchanged. That prevents hallucinated entities from ever entering the KG, at the cost of occasionally leaving a pronoun unresolved.

Validated on 10 stories: **Hybrid wins 5, LLM-only wins 4, 1 tie.** The difference matters more than the score: the LLM-only approach invented "and family" as a KG entity in one story. A wrong fact in a KG is strictly worse than a missing resolution — it creates a false triple that persists.

Note: pronoun replacement can produce grammatically awkward text ("Wang Jiaming feel happy"). This is **not a real problem** for KG generation — the triple extractor works on meaning, not grammatical surface form.

### Entity & Relation Normalization

The V2 resolvers made one LLM call per candidate pair — 25–50 calls per story just for the verification step. V3 replaces this with a **single batch call**: all candidate pairs are numbered into one prompt, the model returns a JSON array of decisions, and the application logic applies them sequentially. The similarity pre-filtering (S-BERT cosine threshold) and the `already_merged` guard are identical to V2 — the results are the same, the API pressure is not. Across a 50-story run this reduces entity/relation verification calls by roughly 90%.

Two other fixes made a significant difference:
- **String normalization before embedding**: lowercasing and stripping punctuation before computing cosine similarity means "John F. Kennedy" and "John Kennedy" are now candidates for merging, where before they were too far apart in embedding space.
- **`CREATE` → `MERGE` in Cypher queries**: the original pipeline used `CREATE` for every triple insert, which silently duplicated nodes and relations each time the pipeline was re-run on the same story. Switching to `MERGE` eliminated this entire class of duplicates.

### Canonical Labeling — Removed

Phase 4 assigned role labels ("Narrator", "Father") to entity nodes for readability. In practice it introduced more noise than signal. The labels added no value to graph queries as already create nodes names were fine. The phase has been removed; the pipeline now runs four stages.

---

## Known Limitations

- **Cross-chunk coreference** — pronouns in chunk N+1 cannot resolve to entities introduced in chunk N; the pipeline has no context-carry between chunks
- **Word Sense Disambiguation** — "house" in "played house" (a game) and "left the house" (a building) become the same KG node; no WSD layer exists
- **LLM entity judgment scope** — the entity resolver sometimes fails to merge story-specific variants because it reasons from general world knowledge rather than the story at hand
- **N-ary / attribute triples** — facts like age or quantity don't fit subject-predicate-object cleanly; `Narrator → WAS_NINE → years_old` is a real example where the current pipeline produces a noise triple

---

## References

- Angeli, G., Premkumar, M. J. M., & Manning, C. D. (2015). Leveraging Linguistic Structure For Open Domain Information Extraction. *ACL 2015 (Stanford OpenIE)*. https://nlp.stanford.edu/pubs/2015angeli-openie.pdf
- Lee, K., He, L., Lewis, M., & Zettlemoyer, L. (2017). End-to-end Neural Coreference Resolution. *EMNLP 2017*. https://arxiv.org/abs/1707.07045
- Huguet Cabot, P. L., & Navigli, R. (2021). REBEL: Relation Extraction By End-to-end Language generation. *Findings of EMNLP 2021*. https://arxiv.org/abs/2110.08329

---

> For the full technical journey — design decisions, failure analysis, story-by-story run observations, and research notes — see [DEVLOG_Week(18-05).md](./DEVLOG_Week(18-05).md).
