# DEVLOG — Week 1: ClarifiGraph

This log covers the technical journey behind each component of the pipeline: what we tried, what broke, why we made the choices we did, and what's still open. It's meant to be a reference for future work, not a summary — the README has the summary.

---

## Coreference Resolution

Coreference resolution is a pre-processing step that runs on the full story text before it's chunked and sent to the triple extractor. The goal is to replace pronouns with the entity names they refer to, so the extractor sees clean text ("Father opened the jar" instead of "He opened the jar").

We went through three approaches.

---

### Approach 1: Basic LLM Rewrite

The simplest possible thing: send the full story to the LLM with a prompt asking it to rewrite the text with all pronouns replaced. First-person "I" was mapped to "Narrator".

**What went wrong:**

- Groq truncates outputs when the story is long enough that the rewritten text approaches the `max_tokens` limit. The result is either an empty string or a cut-off response mid-sentence. This is non-deterministic — the same story might succeed one run and fail the next depending on how verbose the model was.
- The model occasionally invented entities. In one story it inserted "and family" as a noun phrase that didn't exist in the original text. In a KG pipeline, this creates a false node and false triples that persist.
- A debug print statement caused the output to be printed twice in the notebook, making it look like the text had been doubled. The validation check (output length ≤ 2.5× input) would silently pass because 2× the original is within the threshold.

**Verdict:** Works on short stories, unreliable on anything longer. The hallucination risk is low in practice but non-zero, which matters when the output feeds directly into a KG.

---

### Approach 2: FastCoref / LingMessCoref

LingMessCoref is a 90.5M-parameter neural coreference model (`biu-nlp/lingmess-coref`). It processes the full text and returns coreference clusters as lists of span tuples — each cluster groups all mentions (pronouns and noun phrases) that refer to the same entity.

Example cluster: `["Sarah Chen" (0,10), "She" (45,48), "her" (92,95), "Sarah" (130,135)]`

The code then handles the actual replacement:

1. For each cluster, pick the canonical = **shortest proper name** (not a pronoun, not a common noun)
2. Replace only pronoun mentions — leave "the founder", "the old man" etc. as-is
3. Apply replacements **right-to-left** so that earlier span indices aren't shifted by the insertions
4. Append `'s` for possessive pronouns (her → Sarah's), append `himself/herself` for reflexives

This is the standard pipeline from Lee et al. 2017 (End-to-end Neural Coref) following OntoNotes annotation guidelines.

**What went wrong:**

- The canonical selection picked phrases that were technically the shortest *proper* name but were still very long — e.g., "Wang Jiaming from Beijing Chenjingulun High School" because the full name appeared in one mention. The result looked absurd in the replaced text.
- Reflexive-appositive constructs like "Granny herself" would produce "Granny Granny" because spaCy tokenized "herself" as an `appos` (appositive) dependent of "Granny", and the replacement code treated the pronoun as a separate span.
- Possessive `'s` was not appended consistently for short canonical names.
- The dummy "it" in constructions like "It was raining" (`expl` dependency label in spaCy) needed to be filtered out to avoid replacing it with an entity name.

**Why we moved on:**

The `transformers==4.38.0` version pin required by fastcoref causes an `ImportError: cannot import name 'UdopConfig'` in newer transformers. This breaks unrelated parts of the environment. Additionally, LingMessCoref is slow on CPU. We'd be trading one set of problems for another.

---

### Approach 3: Hybrid spaCy + LLM (Current)

The key insight: spaCy is good at *finding* pronoun spans and their grammatical role (subject pronoun vs possessive), but the LLM is better at *resolving* what each pronoun refers to in context. We split the task.

**Stage 1 — spaCy finds the spans:**

- Every token with `pos_ == "PRON"` is a candidate
- `tag_ == "PRP"` → subject/object pronoun (he, she, they, him, her)
- `tag_ == "PRP$"` → possessive pronoun (his, her, their, my)
- Skip tokens with `dep_ in ("expl", "appos")` — dummy "it" and reflexive appositives
- Skip tokens recognized as named entities (`ent_iob_ != "O"`)
- Each surviving pronoun is tagged in the text: `[PRON_1:he]`, `[PRON_2:her]`, etc.

**Stage 2 — LLM fills the mapping:**

The tagged text is sent to the LLM with a compact prompt: for each `[PRON_N:x]` tag, return the entity name it refers to, or null if uncertain. The LLM returns a small JSON object: `{"PRON_1": "Father", "PRON_2": null, "PRON_3": "Wang Jiaming"}`.

**Stage 3 — Code applies replacements:**

- Right-to-left application preserves span indices
- For `PRP$` tags, `'s` is appended to the canonical name
- **Adjacency check**: if the canonical name already appears immediately before the pronoun span, skip (prevents "Father Father" doubling)
- **Confidence threshold**: if fewer than 30% of pronouns in the passage returned a non-null mapping, return the original text unchanged. This is a guard for narrator-voice stories where most pronouns are first-person and have no in-story antecedent.
- **Artifact detection**: after replacement, run `re.search(r"(\b\w[\w\s]{2,30}?)'s \1", resolved)` — if a "word's word" doubling is detected, return original. Catches any remaining concatenation artifacts.
- **Empty response retry**: if Groq returns an empty string (can happen after rate-limit retries), try the call once more before giving up.
- **`max_tokens` raised to 4000**: stories with 40+ pronouns produce large JSON outputs; 2000 tokens was causing truncation.

**10-story evaluation:**

| | Hybrid | LLM-only |
|---|---|---|
| Wins | 5 | 4 |
| Tie | 1 | 1 |

The score is close, but the *type* of failure matters more than the count. LLM-only invented "and family" as a KG entity in one story — that's a hallucinated fact that creates false triples. Hybrid failures are missed resolutions or slightly wrong antecedents — the KG gets a generic or ambiguous triple, not a fabricated one. For KG quality, wrong facts are strictly worse than missing facts.

**A note on grammar:** Pronoun replacement can break subject-verb agreement — "Wang Jiaming feel happy" instead of "feels". This looks wrong in the text but is **not a real problem for KG generation**. The triple extractor reads semantic content (`Wang Jiaming → FEEL → happy`), not grammatical surface form. Fixing agreement would require the LLM to also receive the adjacent verb span and rewrite it — added complexity for zero KG quality benefit.

**Remaining known issues:**

| Issue | Root Cause | Status |
|---|---|---|
| `"Wang Jiaming's happy"` | "He's" tokenized as `He` + `'s` (VBZ); replacing the `He` span leaves an orphaned `'s` | Known cosmetic, non-trivial to fix |
| Reflexive fixed idiom broken | "possess themselves of" — `themselves` replaced with entity name, breaking the phrase | Rare; accept for now |
| Non-determinism on retries | One story: coref triggered on second run but not first, possibly due to rate-limit retry state | Needs investigation |

---

## Entity Normalization

### The V2 Problem

After triple extraction, the KG contains entity nodes that should be the same but aren't — "John F. Kennedy" and "John Kennedy", "Mum" and "Mother". The V2 resolver handled this with a similarity pre-filter followed by pairwise LLM verification: for each candidate pair above the cosine threshold, one LLM call asking "are these the same entity?"

Each call sent: entity A's name + up to 4 graph connections, entity B's name + up to 4 graph connections, and 300 characters of story context. That's roughly 150–200 tokens per call. With 25–50 candidate pairs per story and 50 stories in a batch run, this is 1,250–2,500 LLM calls just for entity verification.

### V3: Batch Call

V3 sends all candidate pairs in a single numbered prompt and gets a JSON array back — one decision per pair. The similarity pre-filter (S-BERT, cosine threshold 0.72) is identical. The `already_merged` guard is applied sequentially after the batch response comes back, so cross-pair conflicts are still handled correctly. Chunks of 50 are used if a story produces an unusually large candidate set.

Fallback on JSON parse failure: log a warning, skip the merge pass. No per-pair fallback — a parse failure means the model returned something unexpected, and that should be visible, not silently hidden by individual retries.

### String Normalization Fix

Before computing embeddings, entity names are lowercased and punctuation is stripped. Without this, "John F. Kennedy" and "John Kennedy" have cosine similarity ~0.65 — below the 0.72 threshold, so they never even become candidates. After normalization they're much closer and the LLM correctly merges them.

### Known Quality Issue: LLM Scope

The verifier sometimes fails to merge entities that a human reading the story would immediately recognise as the same person. The reason is that the LLM reasons from general world knowledge: in the abstract, "Wang" and "Wang Jiaming" *could* be different people. In the context of a short story with one character by that name, they obviously aren't.

Possible fixes: include a longer story excerpt in the verification prompt, use few-shot examples extracted from the same story, or ask the model to return a confidence score and only merge above a threshold.

---

## Relation Canonicalization

Same structure as entity normalization: S-BERT similarity (threshold 0.70) to find candidate pairs, batch LLM call to decide merges.

One additional guard runs *before* the LLM call: `_has_negation_conflict()` checks for semantically opposite pairs — `AFRAID_OF` ↔ `NOT_AFRAID_OF`, `BORN_IN` ↔ `DIED_IN`, `TRAVELED_TO` ↔ `TRAVELED_FROM`. These often have high cosine similarity because the base words are shared, but merging them would destroy meaning. They're blocked unconditionally.

---

## Canonical Labeling — Removed

Phase 4 assigned descriptive role labels to entity nodes (e.g., "Narrator", "Father", "Teacher") using an LLM call per entity. The intent was to make the graph more readable. In practice:

- Ambiguous entities got wrong labels
- The labels were cosmetic — they didn't affect query results
- The phase added API calls and latency with no measurable KG quality improvement

Removed entirely.

---

## Story-by-Story Run Observations

### Story 5238 (3-run comparison)

**Run 1 — Extraction only (41 nodes, 39 relations)**
The raw KG looks reasonable. But two problems are immediately visible:
- "John F. Kennedy" and "John Kennedy" are separate nodes. The extractor faithfully reproduced the text variants; normalization needs to happen at the resolver level.
- `PARTICIPATE_IN` and `participated_in` are separate relation types. Casing normalization (`UPPER_SNAKE_CASE` enforcement) was already in the extraction prompt, but the model didn't always comply.

**Run 2 — With Coreference Resolution**
The resolved text length varied between runs: 2033 characters one time, 1923 another. Coref resolution produced different outputs on different runs — the LLM is non-deterministic. For downstream analysis this makes it hard to draw stable conclusions from a single run.

**Run 3 — With Entity + Relation Resolution**
Some merges were made. But duplicate nodes and relations were still appearing. Root causes identified and fixed:
1. Cypher `CREATE` was being used instead of `MERGE` for every triple insert — each re-run of the pipeline on the same story duplicated all nodes and relations. Switching to `MERGE` fixed this entirely.
2. Entity names not normalized before embedding — fixed with lowercase + punctuation strip.

---

### Story 912 (3-run comparison)

**Run 1 — Extraction only**
One spurious triple: a relation name contained an answer phrase that should have been a node attribute, not a separate endpoint. Example pattern: `(Narrator) --[WAS_NINE_YEARS_OLD]--> (?)`. The relation is doing the work that should belong to the object.

**Run 2 — With Coref**
The same spurious triple didn't appear — the LLM happened not to generate it this time. This is not a structural fix; it's model variance. The underlying issue (attribute facts being forced into SPO form) is still present.

**Run 3 — With Resolution**

Two interesting failure cases:

`Narrator → WAS_NINE → years_old`

This is an **attribute fact** modeled as an SPO triple. "years_old" is not a meaningful entity — it's a fragment of a measurement. The issue isn't with the resolver; it's with the extraction step forcing everything into SPO form. Age, quantity, and state facts need a different treatment (see Research: N-ary Relations).

`Narrator → PLAYED → house` and `Father → LEFT → house`

"House" in "played house" (a children's game) and "house" in "left the house" (a building) become the same KG node. This is **Word Sense Disambiguation failure** — the pipeline has no WSD layer, and the string "house" is treated as a single entity regardless of sense. This is a known hard problem in KG construction from natural language.

---

## Open Research Areas

### OpenIE: What the Community Has Built

Before making further improvements to the extraction step, it's worth understanding the problem space through existing work.

**Stanford OpenIE (Angeli et al. 2015)** applies natural logic inference to decompose complex sentences into short, self-contained SPO triples. The key contribution is *clause collapsing* — a sentence like "The president, who was born in Hawaii, signed the bill" becomes two triples rather than one complex one. Paper: https://nlp.stanford.edu/pubs/2015angeli-openie.pdf

**ClausIE (Del Corro & Gemulla 2013)** identifies clause types (SVO, SVC, SVA, etc.) and maps each to the appropriate triple form. It handles complex multi-clause sentences better than systems that treat every sentence uniformly.

**MinIE (Gashteovski et al. 2017)** focuses specifically on *minimizing over-specific extractions* — removing unnecessary modifiers and adjuncts to produce the shortest valid triple. This is directly relevant to the `WAS_NINE → years_old` problem: MinIE would recognize "nine years old" as a quantity modifier and not extract "years_old" as a standalone entity.

**Key question for this pipeline:** what prompting instructions will get an LLM-based extractor to produce MinIE-style minimal triples, rather than faithfully transcribing every surface-level phrase into an SPO triple?

---

### N-ary Relations and Attribute Modeling

The SPO triple format breaks down on attribute facts: age, dates, quantities, states. `Narrator → WAS_NINE → years_old` is a canonical example of what goes wrong when you force everything into SPO.

The community has several established patterns:

- **Node property**: store `age = 9` directly on the `Narrator` node. Simple and query-friendly, but attributes aren't first-class citizens — you can't make statements *about* the age fact itself.
- **Reification (Wikidata/RDF pattern)**: create a statement node `(:AgeStatement {value: 9})` linked to the entity. This preserves full queryability and allows adding qualifiers (e.g., "age at time of story"). Wikidata uses this universally for non-trivial facts.
- **Filter-out**: drop attribute triples from the KG entirely, extract them separately as node metadata. Simplest operationally; loses some information.

The decision of which pattern to use needs to be made before scaling up. It determines both the extraction prompt (what to tell the LLM to do with "Narrator was nine years old") and the Cypher schema.

---

### Better Entity and Relation Resolution

The current verifier's scope problem (world knowledge vs story knowledge) is a known challenge in entity disambiguation. Some directions:

- **More story context in the prompt**: currently 300 characters of story context. Expanding to the full story or a targeted excerpt around each entity mention might help the model make story-specific decisions.
- **Two-pass resolution**: semantic similarity filter (current) → story-specific LLM judge that receives the sentence(s) where each entity appears, not just the entity name.
- **Confidence scoring**: ask the model to return a `confidence` value alongside each decision; only merge above a threshold (e.g., 0.8). This surfaces uncertain cases for manual review.

---

### Cross-Chunk Coreference

The current pipeline resolves coreference on each chunk independently. If a character is introduced in chunk 1 and referred to by pronoun in chunk 2, the pronoun goes unresolved.

Three viable approaches:

1. **Context carry**: after resolving chunk N, extract all named entities that appeared and pass them as a context header to chunk N+1. Low cost, imperfect (doesn't pass full cluster structure).
2. **Sliding window with overlap**: re-process the last K sentences of chunk N together with the first K sentences of chunk N+1. More accurate, roughly doubles the LLM calls at chunk boundaries.
3. **Full-text resolution**: resolve coreference on the complete story before chunking. Requires a long-context model or the full-text approach to work at all. This is what we'd do if moving to the REBEL/SPIRE triple-level architecture.

---

### Triple-Level Coreference (Future Architecture)

Recent KG/IE literature (REBEL 2021, SPIRE 2022) argues against text-level pronoun replacement for KG pipelines entirely. The argument: modifying the text introduces grammar artifacts and is fragile. Instead:

1. Run coreference → get a cluster ID for every mention span
2. Run triple extraction on the **original unmodified text**
3. When a triple's subject or object is a pronoun → look up its span in the cluster map → substitute the cluster's canonical name in the triple output

The text never changes. Grammar artifacts (agreement, contractions, fixed idioms) are not possible because no text is modified. The only cost is that the extractor needs span-level cluster output from the coref model, and the post-processing step needs to map extracted spans back to clusters.

This is likely the right architecture for production use. The hybrid approach is a pragmatic stepping stone.

---

## References

- Angeli, G., Premkumar, M. J. M., & Manning, C. D. (2015). Leveraging Linguistic Structure For Open Domain Information Extraction. *Proceedings of ACL 2015 (Stanford OpenIE)*. https://nlp.stanford.edu/pubs/2015angeli-openie.pdf
- Lee, K., He, L., Lewis, M., & Zettlemoyer, L. (2017). End-to-end Neural Coreference Resolution. *Proceedings of EMNLP 2017*. https://arxiv.org/abs/1707.07045
- Huguet Cabot, P. L., & Navigli, R. (2021). REBEL: Relation Extraction By End-to-end Language generation. *Findings of EMNLP 2021*. https://arxiv.org/abs/2110.08329
