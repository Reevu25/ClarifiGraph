# Research Notes

Running notes for the research direction behind the **ambiguity_clarification_pipeline_test** package. Engineering/architecture lives in [CLAUDE.md](CLAUDE.md); this file holds findings, evidence, and open questions that feed the paper. The 2-month roadmap, Abg-CoQA comparison protocol, and metric design are in CLAUDE.md's "Research & evaluation roadmap" section — not duplicated here.

---

## Finding 1 — Multi-hop clarification: when it is produced, and what survives Step 4

**Date:** 2026-06-14 · **Status:** confirmed end-to-end · **Relevance:** the "multi-hop is the research contribution" framing.

Multi-hop = a **nested** clarification: a user reply that leads to *another* clarification turn instead of a `FinalAnswer`. The disambiguation walks the KG, and an intermediate hop-relation (e.g. `SUPERVISES`) becomes a meaningful clarification turn. This is the claimed contribution over flat single-fork agent/coreference clarification.

### 1.1 Multi-hop is rare in the CoQA corpus, and it is a KG-*shape* property — not story length

- Across all **51** Step-1 algo trees (`outputs/algo_ambiguity_tree/`), exactly **1 of 228** ambiguous relations is genuinely multi-hop (nested-ambiguous depth ≥ 2): `LOCATED_IN` in story `3azhrg4cu4ktme1zh7c2…`.
- Every other relation is single-fork agent/coreference: "who did X?", N competing subjects, each resolving in one step.
- In the **collapsed** outputs there are **zero** multi-hops. Verified structurally, not by eyeballing:
  - **270 Replies == 270 FINALs** across the corpus — every reply goes straight to a final answer; if multi-hop existed, some replies would feed a second clarification and Replies would outnumber FINALs.
  - clarification-node count == relation count in every file — exactly one clarification per relation, never a nested second.
- **Story length does not help.** Multi-hop needs chained/transitive relations (A→B→C→D); that is graph topology, independent of text length. A longer story yields more *single-fork* "who did X?" ambiguities — more flat trees, not deeper ones.
- The lone real case (`3azhrg4cu4ktme1zh7c2…` `LOCATED_IN`) **never reached the collapsed output** — it was dropped at **Step 2**, before any collapse logic, by the answer-aware *same-answer drop*: its branches differed in path but all resolved to the same final answer ("Pennsylvania"). So the corpus shows 0 surviving multi-hops for two independent reasons (scarcity + Step-2 drop), neither of which is the Step-4 collapse studied below.

### 1.2 Structural trigger for a nested fork

Read off the recursion in `clarify_all_ambiguity.py` (the candidate-building loop in `_build_clarification_tree`):

> A branch becomes a nested clarification (`ambiguous: true`) only when, after navigation reaches some node, that node has **≥ 2 candidates**, where a candidate is either:
> - **stop-here** — the node has its own outgoing `target_relation` edge ("is the answer *me*?"), or
> - **continue** — a child from which `target_relation` is still reachable ("or the thing I *point to*?").

**Minimal recipe:** a navigated node that **BOTH** is an answer (owns a `target_relation` edge) **AND** points onward to another `target_relation` answer — with that node reached via *non-target* navigation relations, not as a top-level subject.

Two corollaries, both verified empirically:
- **Detection is purely structural; names are irrelevant.** Swapping a proven spatial topology entity-for-entity into authorship terms nests identically (depth 2 either way).
- **Chaining the *same* relation directly does NOT nest.** `A WROTE B WROTE C` as top-level subjects → the algo splays the subjects flat. The second target edge must be reached *through* a non-target hop (e.g. `LEADS`, `INCLUDES`, `SUPERVISES`).

> Engineering history note: the failed attempts to build a nesting graph all failed because they changed the *topology* (dropped the non-target navigation hop), not because of entity names. The fix was to clone the known-good spatial topology and only rename entities.

### 1.3 The Step-4 spatial-vs-non-spatial survival rule — **the key result**

Step 4's granularity collapse (`FALSE_POSITIVE_PROMPT` in `collapse_false_positives_v2.py`) fires **only** when "one option PHYSICALLY CONTAINS the other":
- town ⊂ building, country ⊂ city, general location ⊂ specific address, event ⊂ sub-event.
- Everything else is explicitly **TRUE_AMBIGUITY**: different people, different events, different roles/facts, any options with meaningfully different answers. Prompt rule: "when in doubt, ALWAYS choose TRUE_AMBIGUITY."

Consequence:

| Inner-fork type | Example | Survives Step 4? | Why |
|---|---|---|---|
| **Spatial containment** | "the Federal District Court, or Center City where it sits?" | ❌ collapsed | Center City ⊂ Philadelphia → merged. Branch flips `ambiguous: true → false`; the two leaves merge into one `FinalAnswer` of **length 2** (collapse fingerprint). |
| **Non-spatial** (people / documents / roles / facts) | "the document Doyle wrote, or the one by Hale, whom Doyle supervises?" | ✅ preserved | Neither entity contains the other; containment test cannot fire. Survived Steps 2→3→4 intact, clean per-hop authorship, even surfaced the intermediate `SUPERVISES` relation as a clarification turn. |

**Tension worth owning in the paper:** location chains (X in Y in Z) are the *most natural* source of multi-hop structure, and they are exactly what Step 4 is built to flatten. So a naive "find multi-hop in location data" approach will report ~0 survivors even though the pipeline produced them.

### 1.4 Sharp conclusion (for the writeup)

> The pipeline **generates and preserves** multi-hop clarification end-to-end; Step 4 specifically — and arguably correctly — flattens the **spatial-containment** subtype, while entity/role/authorship chains pass through intact.

This is a precise, falsifiable claim with a controlled contrast (§1.3 table), not "the pipeline can't do multi-hop."

### 1.5 Open question / design judgment

Is collapsing "a building vs. the neighborhood it sits in" the right call? The granularity judge treats them as the same place, but "the Federal District Court" and "Center City" are arguably *distinct answers* to "where is it?" (a building vs. a district) — collapsing loses real information. If we want spatial multi-hops to survive too, the containment judge would need tightening (e.g. keep the fork when each level is a named, separately-referenced entity in the story). Deferred; flagged as a design choice, not asserted as a bug.

### 1.6 Reproduction artifacts

Hand-crafted, in `coqa_kg_models/`. **These synthetic story IDs are not in CoQA**, so the LLM steps require the matching `--coqa-path` file or they fail with a "not numeric" index error — the pipeline reads story text from the **CoQA dataset**, *not* from `outputs/stories/`.

| KG file | CoQA file | Story ID | Demonstrates |
|---|---|---|---|
| `multihop_test_kg.json` | `multihop_test_coqa.json` | `multihop_courthouse_story1`, `multihop_supplychain_story2` | **Spatial** `LOCATED_IN` multi-hops. Step-2 nesting + Step-4 **collapse**. Leaf answers made distinct so the Step-2 same-answer drop does not pre-empt. |
| `multihop_nonspatial_kg.json` | `multihop_nonspatial_coqa.json` | `multihop_authorship_story3` | **Non-spatial** authorship `WROTE` multi-hop (Marsh / Reyes / task-force → Doyle → Hale). Multi-hop **surviving** Step 4. Inner fork = two distinct people. |

**The surviving non-spatial tree** (collapsed output, story 3):
```
WROTE
└── ❓ "Who wrote what in this corruption case?"
    └── 🔎 Marsh's doc / Doyle's side of the task force / Reyes's doc?
        ├── Marsh  → ✅ the Crime Report
        ├── Doyle's side → 🔎 "Doyle's own write-up, or Hale's (whom Doyle supervises)?"   ← nested, SURVIVED
        │     ├── Doyle → ✅ the Field Notes
        │     └── Hale  → ✅ the Arrest Memo
        └── Reyes  → ✅ the Witness Statement
```

**Reproduction steps:**
1. Delete any cached `outputs/**/*<story_id>*` first — the structural skip-checks do **not** detect content changes to a KG/story at a fixed `story_id`, so a re-run would otherwise skip.
2. Run: `python -m ambiguity_clarification_pipeline_test.run_kg_pipeline_v2 --graph <kg>.json --coqa-path <coqa>.json --story-ids <id> --openrouter-api-key … --openrouter-model … --openrouter-provider …`
3. Inspect the `collapsed_*` tree: a **surviving** multi-hop has an inner node still `"ambiguous": true`; a **collapsed** one is `"ambiguous": false` with a length-2 `FinalAnswer`.

**Quick depth check (Step 1 only, no LLM / no CoQA needed):**
```python
def amb_depth(n):
    if not isinstance(n, dict): return 0
    bc = max([amb_depth(c) for c in (n.get('user') or {}).values()] + [0])
    return (1 + bc) if n.get('ambiguous') else bc
# depth >= 2  ==>  genuine multi-hop
```
