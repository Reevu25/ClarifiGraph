# CLAUDE.md

Guide for working with the **ambiguity_clarification_pipeline_test** package. This is a knowledge-graph (KG) based pipeline that detects ambiguous relations in story graphs (CoQA), generates multi-turn clarification dialogues, post-processes them for naturalness, and collapses false positives. It also ships two **LLM-only baselines** for comparison.

Entry points:
- [run_kg_pipeline_v2.py](run_kg_pipeline_v2.py) — main KG pipeline (Steps 1–4), Gemini → GROQ → OpenRouter
- [run_llm_pipeline.py](run_llm_pipeline.py) — LLM baselines (Option A + Option B), GROQ-only
- [run_evaluation.py](run_evaluation.py) — batch evaluator comparing pipeline algo trees vs LLM baselines

---

## Quick start

Run from the **parent** directory (so the package import path resolves):

```powershell
python -m ambiguity_clarification_pipeline_test.run_kg_pipeline_v2 `
  --graph ambiguity_clarification_pipeline_test/AdjList_20.json `
  --story-ids 3679 `
  --openrouter-api-key sk-or-... `
  --openrouter-model openrouter/nvidia/nemotron-3-super-120b-a12b:free
```

Common flags:
- `--graph PATH` — adjacency-list JSON of story graphs (default: [AdjList_20.json](AdjList_20.json))
- `--story-ids 3679,5238` — comma-separated subset; omit to process every story in the graph
- `--coqa-path PATH` — CoQA dataset for story text (default: [coqa-train-v1.0.json](coqa-train-v1.0.json))
- `--prior-turns K` — number of unambiguous Q/A turns to prepend before the ambiguous turn (default: 2, matching Abg-CoQA's 2-turn-history protocol; K=0 = legacy turn-0 behaviour)
- `--model openrouter/<model-id>` — shorthand to route both Step 2 and Step 3/4 to OpenRouter (e.g. `--model openrouter/deepseek/deepseek-v4-pro`); overrides `--openrouter-model`
- `--openrouter-provider NAME` — pin OpenRouter to a specific upstream provider (e.g. `deepseek`); routes exclusively to that provider and skips Gemini/GROQ entirely
- `--skip-step1`..`--skip-step4` — bypass individual steps
- `--dotenv-path PATH` — override `.env` location

---

## Pipeline architecture

Five sequential stages, each idempotent (re-runs skip work already on disk via `_stepN_done` checks in [run_kg_pipeline_v2.py:307-417](run_kg_pipeline_v2.py#L307-L417)).

### Step 0 — Story extraction
[run_kg_pipeline_v2.py:420-440](run_kg_pipeline_v2.py#L420-L440)
Pulls raw story text from CoQA → writes `outputs/stories/story_<id>.{txt,json}`.

### Step 1 — Ambiguity detection (algorithmic, no LLM)
[kg_pipeline/step1_ambiguity_detection/algo.py](kg_pipeline/step1_ambiguity_detection/algo.py)
- Finds relations appearing under multiple source nodes
- Splits graph into components ([component_extractor.py](kg_pipeline/step1_ambiguity_detection/component_extractor.py))
- Builds disambiguation trees with cyclic-graph handling ([cyclic_kg_disambiguation.py](kg_pipeline/step1_ambiguity_detection/cyclic_kg_disambiguation.py), [clarify_all_ambiguity.py](kg_pipeline/step1_ambiguity_detection/clarify_all_ambiguity.py))
- Collapses structurally convergent paths ([tree_collapse.py](kg_pipeline/step1_ambiguity_detection/tree_collapse.py))
- Output: `outputs/algo_ambiguity_tree/algo_ambiguity_tree_<id>.json`

#### Cyclic-graph robustness (two guards in `clarify_all_ambiguity.py`)

Multi-hop clarification is the research contribution: a relation is disambiguated by walking the KG from a centroid and asking "which way?" at each fork, so intermediate hop-relations become meaningful clarification turns. On **cyclic** KGs the original recursion exploded — it burned only the *traversed path edge*, never the *resolved target edges*, so short cycles let it re-reach and re-clarify the same target edges through irrelevant relations (e.g. `3v5q80fx` `BROTHER_OF`: 33 nodes / depth 8; `SPOKE_TO`: 134 nodes / depth 10, full of `SPOKE_TO`/`WORRIED_ABOUT`/`PUZZLED_BY` navigation turns). Two additive guards fix this:

1. **Node-level no-revisit** — a continue-candidate is dropped if its node is already on the current root→here path, and path nodes are passed to `can_reach` as `blocked_nodes` so reachability can't loop back through them. This is the core fix.
2. **Cycle-gated clarification-turn cap** (`max_clarify_turns=3`, param on `clarifyAmbiguity2`) — only armed when `_component_has_cycle()` is true. When a fork would exceed the budget it resolves instead of asking again, emitting all still-reachable target edges (`_reachable_target_answers`) as one `FinalAnswer`.

**Acyclic graphs are provably unaffected**: the cap is disabled on acyclic components, and node-no-revisit is a no-op on a DAG (a descendant can never reach an ancestor, so nothing is ever blocked). Verified: every acyclic relation in `coqa_abg_kg_claude.json` is byte-identical before/after; cyclic-but-already-small relations are unchanged too. Post-fix `3v5q80fx` `BROTHER_OF`/`SPOKE_TO` resolve in one turn (depth 2, 4 nodes each); the on-disk artifact shrank 545 KB → 7 KB.

#### Clarification-option relabeling (post-Step-1, in `run_step1`)

Step 1 labels a clarification option by the *first hop* node reached toward the answer (multi-hop branches in `clarify_all_ambiguity.py`) or by the arbitrary *component root* (the multi-component splice in `algo.py:124`), **not** by the entity that owns the answer relation. That makes the rendered clarification name the wrong entity — e.g. "sisters-in-law" when the writer is James, or "Steven Armento" / "the jury" when the person who WORKED_AS is Daniel Enchautegui.

`_relabel_clarification_options` ([run_kg_pipeline_v2.py](run_kg_pipeline_v2.py), called at the end of `run_step1`) rewrites every option — and its parallel `user`-map key — to `currentPath[-1][0]` of its branch (the node that emits the `FinalAnswer`), then drops branches that now share a subject (first wins; same subject ⇒ same answer, so the dropped branch is redundant). The option's second element (edge relation) is preserved so `clarificationOptions[0][1]`-based phrasing / `@@start` detection in Step 2 is unaffected. Applied recursively. This fully resolves the "Known residual" below for the *label* (the source entity now drives the label); it does **not** make the semantic judgment of whether a relabeled multi-hop subject (e.g. SOLD→"Huqi's Team") is a real answer vs. a navigation waypoint — that is Step 4's job.

Known residual (pre-existing): `FinalAnswer` records only the destination node + relation, not the source, so two distinct routes to the same target node still resolve to the same answer (now correctly deduped by the relabel pass).

### Step 2 — Dialogue generation (LLM, Flash model)

Step 2 is split into two sub-steps:

**Step 2a — Prior-turn generation** ([kg_pipeline/step2a_prior_turns/](kg_pipeline/step2a_prior_turns/))
- Generates K unambiguous Q/A turns that precede the ambiguous turn, matching Abg-CoQA's mid-dialogue protocol
- Prior turns are **branch-independent** (identical for every branch of a relation), drawn from subject-neutral KG edges so the opening question stays ambiguous wrt the prior context
- Applies three-layer ambiguity-preservation stack (see "K-parameterized pipeline extension" in Research section)
- Records per-relation outcome in `prior_turns_stats` (reason: `ok`, `no_neutral_edges`, `name_leak:<subject>`, `judge_resolved`)

**Step 2b — Ambiguity dialogue generation** ([kg_pipeline/step2_dialogue_generation/dialogue_generator.py](kg_pipeline/step2_dialogue_generation/dialogue_generator.py))
- DFS-traverses the algo tree, prompting the LLM with 4 templates (initial Q, clarification Q, user reply, final answer)
- Runs the contextual-ambiguity LLM judge per relation that has prior turns; strips prior turns (→ K=0) on a `"resolved"` verdict
- Prepends surviving prior turns to every branch's dialogue and stamps `prior_turns_k` / `prior_turns_count` onto each record. Prior turns are branch-independent, so the **tree** stores them once on the relation root (`rel_node["prior_turns"]`) and the visualizer renders the block once under the clarification (not duplicated per branch). The flat datasets (Steps 2/3/4) re-source that single block per branch, so each training example stays self-contained / Abg-CoQA-shaped.
- Deduplicates by ambiguous-turn-onward content within each (story, relation); keeps the variant with the largest K′
- Drops relations left with <2 branches after dedup
- Produces conversational tree + flat dialogue dataset + ASCII viz
- Outputs: `outputs/conversational_ambiguity_trees/`, `outputs/conversational_datasets/`, `outputs/tree_visualizations/`

#### Answer-aware initial question + same-answer drop

The opening ("ambiguous user") question was originally generated from the story + bare relation name only (`INITIAL_QUESTION_TEMPLATE`), blind to what each branch resolves to, with the prompt ordering the model to be "vague" yet "grounded". With no view of the branches the model invented a unifying theme — questions naming entities absent from the story ("Where is that building?"), describing only one branch, or whose answer was unrelated to any branch.

Fix (`INITIAL_QUESTION_AWARE_TEMPLATE` + `llm_initial_question_aware`): for each **top-level ambiguous** relation the initial question is now generated *answer-aware* — the model is shown every branch as `subject → resolved answer` (via `_branch_answer_summary` / `_resolved_objects`) and must produce one question that **every** branch genuinely answers, grounded only in story entities, ambiguous only about *which* subject is meant. The output is JSON; the question is validated against the downstream contract (single `?`, no quotes) and falls back to the relation-only generator on any parse/validation failure. Inner-edge (non-top-level) relations keep the old generator — their initial question is never used as an opening turn. No extra LLM call (it replaces the old initial-question call).

The same call makes **two** ambiguity judgments (replacing the old single `genuinely_ambiguous` field): `answers_differ` (do the branches resolve to genuinely different answers?) and `opening_referentially_ambiguous` (is the *opening question as phrased*, read against the story with the candidate list hidden, still open between ≥2 candidates?). `llm_initial_question_aware` folds both into the returned `genuinely_ambiguous` boolean. Relations failing **either** are recorded in `flagged_unambiguous_relations` and **dropped** by `run_story_pipeline` before any dialogue is generated, so they never reach the dataset/tree/viz. (Default is "ambiguous unless the model explicitly says false," to avoid over-dropping genuine ambiguities.)

`answers_differ=false` is the original same-answer drop (e.g. Olympics `COMPETED_IN` → all "London"); it **also** fires on a **symmetric/directional same-edge pair** — two branches that are the same relation over the *same pair of entities* with the roles merely swapped ("Ormsgill spoke to Nares" vs "Nares spoke to Ormsgill"; `MARRIED` X↔Y), which is one fact viewed from either end, not two competing referents, and which the bare-name opening question can't even encode a direction for. This drops such relations pre-generation; Step 4's `collapse_equivalent_answers` (case 2) is the backstop if one slips through. `opening_referentially_ambiguous=false` is the new guard: it catches openers that are referentially **captured by one salient story entity** even though the branch answers differ — a bare pronoun/demonstrative whose antecedent the story singles out ("Who's he?" when one man dominates; "What kind of country is it?" when one country does), or a degenerate/reflexive branch leaving only one real reading ("Where did that happen?" with a spurious "where Chicago is" → "Chicago is in the USA" option). On a referential-capture verdict the pipeline **re-crafts once** (`_RECRAFT_RULES`: an extra instruction telling the model how the previous opener failed and forcing the referring expression to range over the whole candidate set) and only flags the relation for drop if the re-craft is *still* captured. The reflexive-branch case is additionally caught at **Step 4** by a 4th drop criterion (`REFLEXIVE / DEGENERATE`) in `SPURIOUS_OPTION_PROMPT`.

**Prior-turn-aware opening question (K≥1).** When a relation has prior turns (Step 2a), the *same* answer-aware call is also shown those turns and instructed to keep the question ambiguous *with respect to them* — specifically, to avoid a bare demonstrative/pronoun ("that film", "this book", "it") whose nearest antecedent would be a prior-turn entity, and instead scope the reference across the candidate set ("one of the other books mentioned"). Without this guard, prior turns about a single salient **non-candidate** entity (e.g. the alphabetically-first film `50/50`, whose two edges the selector used to dump as the prior turns for nearly every relation) let coreference bind "that film" to that entity — collapsing the ambiguity and often pointing at an entity that is not even a clarification option (*distractor capture*). Threaded via `run_story_pipeline(prior_turns_by_relation=…)` → `build_question_bank_llm` → `llm_initial_question_aware(prior_turns=…)`; the prior block is branch-independent so one shared block is passed per relation. Still no extra LLM call. Layer 3 of the preservation stack (below) backstops any demonstrative that slips through.

#### Clarification question must name options BY NAME ONLY (no answer leak)

The clarification turn's only job is to ask *which* option the user meant — it must NOT begin to answer the question. `CLARIFICATION_QUESTION_TEMPLATE` previously *instructed* the model to use each option's resolved fact to phrase the relation's "direction", which leaked the answer into the clarification: "Do you mean Ormsgill **speaking to Nares**, or Nares **speaking to Ormsgill**?", "Silas Watson, **who's Kenneth's guardian**, or Kenneth Forbes, **who's friends with the girls**?". The template now lists option names verbatim and **forbids** any descriptor, role, relative clause, or answer hint after a name (the per-option facts are passed only as "background for your understanding", explicitly forbidden in the output) — so the turn reads "Do you mean Ormsgill or Nares?". This rule is enforced at every stage that touches the clarification question: Step 2 (`CLARIFICATION_QUESTION_TEMPLATE`), Step 3 (`POSTPROCESS_PROMPT` "Problem 5" — the naturalness rewrite must keep bare names; its old Problem-3 "GOOD" example that added descriptors was corrected), and Step 4 (the `rewritten_clarification_question` instructions in both `SPURIOUS_OPTION_PROMPT` and `EQUIVALENT_ANSWER_PROMPT`). Trade-off: for a symmetric relation the bare names alone no longer encode direction — but such relations are dropped as non-ambiguous anyway (see the symmetric-pair note above), so this is moot for surviving relations.

### Step 3 — Post-processing (LLM, Pro model)
[kg_pipeline/step3_postprocessing/postprocess_v2.py](kg_pipeline/step3_postprocessing/postprocess_v2.py)
- Rewrites mechanical LLM turns into natural language while preserving tree structure
- Per-relation processing with per-node fallbacks (keeps original on LLM failure)
- `_reattach_prior_turns` ([run_kg_pipeline_v2.py](run_kg_pipeline_v2.py)) copies the shared `prior_turns` block from the original Step-2 **relation root** onto the rewritten tree root after each relation is processed — the LLM rewrite only echoes structural + text fields and would otherwise silently drop this auxiliary metadata. `tree_to_dialogues` then re-sources that single block and splices it once in front of each branch's flat dialogue.
- Outputs: `outputs/postprocessed_ambiguity_trees/`, `outputs/postprocessed_datasets/`, `outputs/postprocessed_tree_visualizations/`

### Step 4 — False-positive collapse (LLM, Pro model)
[kg_pipeline/step4_false_positive_collapse/collapse_false_positives_v2.py](kg_pipeline/step4_false_positive_collapse/collapse_false_positives_v2.py)
- LLM judges which ambiguous splits are spurious given the story; collapses those nodes
- Outputs: `outputs/collapsed_ambiguity_trees/`, `outputs/collapsed_datasets/`, `outputs/collapsed_tree_visualizations/`

Three judgments run per resolved ambiguous node (`walk_and_collapse`, bottom-up):

1. **Per-option pruning** (`prune_spurious_options`, runs first) — `FALSE_POSITIVE_PROMPT` only ever *merged a whole node* for spatial-containment granularity (town vs building); it could not remove a single bad option. `SPURIOUS_OPTION_PROMPT` audits each option individually (shown with its resolved answer via `_options_with_answers_block`) and drops only the clearly spurious ones: **mislabelled** (answer is about a different entity than the option names), **duplicate** (same answer as another kept option), **not grounded** (story doesn't support that entity answering this question), or **reflexive/degenerate** (the option only "answers" by re-reading the question's referent as an entity already named in its own answer — e.g. a "where Chicago is" → "Chicago is in the USA" branch under "Where did that happen?", which is a trivial restatement, not a competing reading). It is conservative ("when in doubt, keep"; never below 2 unless all collapse to one) and rewrites the clarification question to name only survivors. If one genuine option remains, the node collapses to that single answer (`_collapse_to_single_answer`) and the relation is then dropped by `process_story` (no ambiguity left). On parse failure it keeps everything.
2. **Same-fact answer-equivalence collapse** (`collapse_equivalent_answers`, runs second) — `prune_spurious_options` keeps every genuinely distinct answer, including two *different people*, so it cannot catch the case where the branches resolve to answers that convey the **same underlying fact/event** phrased from different subjects: a town vs "its residents" both lacking electricity (`LACK`), one mutual fight described from each side (`ATTACKED`), the same record defended by Romney and his adviser (`DEFENDED`), "no texting during meals" from two parents (`PROHIBITS`), or a **symmetric/directional same-edge pair** (the same relation over the same entity pair with roles swapped — `SPOKE_TO` Ormsgill↔Nares, `MARRIED` X↔Y; case 2 of the prompt). `EQUIVALENT_ANSWER_PROMPT` partitions options into groups by **answer** equivalence (each shown with its resolved answer) and keeps the most-complete representative per group. It is **same-fact-only and conservative**: genuinely distinct people/facts (Janis Joplin vs Jimi Hendrix, both "career shortened by addiction" but different people) stay in separate groups and are kept; on doubt it splits. If everything collapses to one group the node becomes a single answer (via the shared `_apply_kept_keys` → `_collapse_to_single_answer`) and the relation is dropped by `process_story` — i.e. the "ambiguous" question was not actually ambiguous. On parse failure it keeps everything. Adds one LLM call per resolved ambiguous node.
3. **Granularity collapse** (`check_false_positive`, unchanged) — the original whole-node spatial-containment merge, run on the survivors of 1+2.

`prune_spurious_options` removes e.g. a `QUESTIONED→Elizabeth` option whose answer is actually about Helen; `collapse_equivalent_answers` removes a redundant branch whose answer means the same as a kept one. Both share `_apply_kept_keys` (apply a `(kept_keys, rewritten_cq)` decision, collapsing to a single answer when one option remains) and `_parse_json_block` (JSON extractor). Adds two LLM calls per resolved ambiguous node (prune + equivalence).

#### Multi-hop clarification — when it is produced, and what survives Step 4

Empirical findings on whether the pipeline emits **nested** (multi-hop) clarification, the structural trigger for it, and the Step-4 **spatial-vs-non-spatial survival rule** (spatial-containment multi-hops collapse by design; entity/role/authorship chains survive) are written up as research notes in [Research.md](Research.md) §1, with reproduction artifacts in `coqa_kg_models/multihop_*`. Keep that file as the source of truth for the multi-hop story; this is just a pointer.

---

## LLM-only baselines ([run_llm_pipeline.py](run_llm_pipeline.py))

Comparison baselines that bypass the KG pipeline. Both use **GROQ exclusively** (via OpenAI-compatible API) — no Gemini/OpenRouter fallback here.

### Option A — relations given
[llm_pipeline/option_a/generate_model_response.py](llm_pipeline/option_a/generate_model_response.py)
The LLM is **handed the relation names** discovered by Step 1 of the KG pipeline (loaded from `outputs/algo_ambiguity_tree/`) and must build clarification trees for each. Tests whether the pipeline's *tree structure* adds value beyond knowing *which* relations to disambiguate.
- Requires Step 1 algo tree to exist first
- Output: `outputs/ambiguity_trees_llm/conversational_dataset_ambiguity_tree_<id>_llm.json`
- Viz: `outputs/tree_visualizations_llm/conversational_dataset_tree_visualization_<id>_llm.txt`

### Option B — fully independent discovery
[llm_pipeline/option_b/generate_direct_llm_response.py](llm_pipeline/option_b/generate_direct_llm_response.py)
The LLM gets **only the story text** and must discover ambiguous aspects, generate questions, and build the tree from scratch. No KG, no ground truth.
- No Step 1 dependency
- Output: `outputs/ambiguity_trees_llm_direct/conversational_dataset_ambiguity_tree_<id>_llm_direct.json`
- Viz: `outputs/tree_visualizations_llm_direct/conversational_dataset_tree_visualization_<id>_llm_direct.txt`

### Invocation

```powershell
python -m ambiguity_clarification_pipeline_test.run_llm_pipeline `
  --story-ids 5238,2006 `
  --groq-api-key gsk_... `
  --model openai/gpt-oss-120b
```

Flags:
- `--story-ids` — **required**, comma-separated
- `--skip-option-a` / `--skip-option-b` — run only one baseline (both set ⇒ error)
- `--quiet-children` — suppress detailed per-call logs from `option_a_mod` / `option_b_mod`
- `--temp-output` — write to `outputs/llm_only_temp_runs/run_<timestamp>/{option_a,option_b}/` instead of standard dirs (useful for A/B experiments without overwriting canonical outputs)
- `--temp-output-root PATH` — explicit temp root (only honored with `--temp-output`)

Logs land in `outputs/llm_only_logs/llm_pipeline_<timestamp>.{txt,json}`.

### Shared module conventions

Both option modules follow the same pattern:
- Module-level `_client: Optional[GroqLLMClient]` initialized once via `init_client(api_keys, models)`
- `set_verbose(bool)` toggles per-call logging (driven by `--quiet-children`)
- `set_trimmed_chat(bool)` + `MAX_HISTORY_PROMPT_CHARS=7000` / `MAX_HISTORY_PROMPT_TURNS=18` control chat-history truncation
- `RETRY_LOOPS = 3` for malformed-JSON retries
- `normalize_decision_payload()` accepts **both** `clarificationOptions` (camelCase) and `clarification_options` (snake_case) from LLM output, since prompts may produce either

### Idempotency

`_option_a_done` / `_option_b_done` ([run_llm_pipeline.py:143-161](run_llm_pipeline.py#L143-L161)) validate:
- Output JSON parses and has the expected story-id root
- Every node satisfies `_is_valid_conv_like_node` (recursive ambiguous/clarification_options/user/FinalAnswer schema)
- Viz file contains every relation name as substring
- **Option A additionally**: relation set must exactly match the algo tree's relation set

Note: temp-output runs use `_option_output_done` directly against the temp paths rather than `_option_a_done` / `_option_b_done`, since the canonical-path predicates would always miss.

---

## Evaluation ([run_evaluation.py](run_evaluation.py) + [evaluation/evaluate.py](evaluation/evaluate.py))

`run_evaluation.py` is a thin **subprocess driver** — it shells out to `python -m ambiguity_clarification_pipeline.evaluation.evaluate` per (story_id × mode) pair with a 300s timeout, parses for the literal string `"SKIPPING Story"` in stdout to distinguish skipped from completed runs, and tallies completed/skipped/failed.

```powershell
python -m ambiguity_clarification_pipeline_test.run_evaluation `
  --story-ids 2278,5238,2006 --mode both --quiet --stop-on-error
```

The real work lives in [evaluation/evaluate.py](evaluation/evaluate.py), which compares an algo tree (treated as ground truth) against an Option A or Option B LLM tree and emits a human-readable report into `outputs/evaluation/evaluation_<story>[_option_b].txt`.

### Metrics implemented

| # | Metric | Mode | Computation |
|---|--------|------|------|
| 1 | **Structural stats** | both | recursive `tree_stats`: depth, total_nodes, leaves, ambiguous_nodes, avg branching |
| 2 | **Entity coverage** | both | union of all entities across tree; fuzzy Jaccard match @ threshold 0.5; reports recall, precision, mean overlap |
| 3 | **Ambiguity detection P/R/F1** | both | per-node TP/FP/FN/TN on the `ambiguous` boolean during recursive `check()` |
| 4 | **Clarification options P/R/F1** | both | greedy best-match Jaccard @ 0.4 between option-string sets at each ambiguous node |
| 5 | **Final answer P/R/F1** | both | same Jaccard-greedy matching applied to `FinalAnswer` lists at leaves |
| 6 | **Relation discovery recall** | option_b | two-pass fuzzy matching (5-char prefix name similarity → name+entity combined `0.4·name + 0.6·entity`) |

### Critical assessment

These metrics are a reasonable v1 but have known weaknesses (worth fixing before publishing):

**Soundness issues**
- **Greedy bipartite matching for options/answers**: `check()` walks LLM options in input order and grabs the first algo option with Jaccard ≥ 0.4. This is not optimal — switching to **Hungarian assignment** on the Jaccard cost matrix would remove order-dependence and give reproducible scores.
- **Entity coverage `overlap = (recall + precision) / 2`**: the code itself comments *"harmonic would be better but this is simpler"* — replacing with F1 is a one-line fix that makes the metric directly comparable to standard IR literature.
- **Stop-word list is ad-hoc** (13 words, English-only, hand-coded in [evaluate.py:62](evaluation/evaluate.py#L62)). Tokenization strips all non-`[a-z0-9]` characters — so hyphenated entities like "New York-based" lose information. Tying to a standard tokenizer (spaCy / HuggingFace) would be defensible in a paper.
- **No stemming/lemmatization** (deliberate per docstring) means "represents" vs "represented" miss as an exact word match and only catch via the 5-char prefix heuristic in `relation_name_similarity`. The prefix trick is brittle: `REPRESENTED_STATE` ↔ `REPRESENTS_LOCATION` matches (good) but `DEFEATED` ↔ `DEFENDED` also matches (false positive) — the comment claims it rejects this but `defe` is a 4-char shared prefix and `_prefix` uses 5, so behavior depends on exact word length.
- **Recursion only follows *matched* branches** (`check()` line 304). FP/FN counts therefore omit entire subtrees the LLM hallucinated or missed below the first divergence — meaning the reported P/R/F1 systematically **understates** disagreement on deep trees. Two-tree edit distance (TED) or **tree-aware F1** (counting all (path, label) pairs) would fix this.
- **No statistical significance / no aggregation across stories**: the batch runner prints counts but produces no aggregated JSON. There's no way to compute mean ± std across the corpus or run paired tests against baselines.
- **Single ground truth assumption**: the algo tree is taken as gold, but the algo itself is a heuristic. Without human-annotated reference trees on a held-out set, every number here is *agreement with the pipeline*, not *correctness*.

**Coverage gaps**
- **Dialogue quality** (the Step-2/3 output, which is the actual user-facing artifact) is **not evaluated at all** — only tree structure is scored. No fluency, no faithfulness-to-story, no turn-coherence metric.
- **No calibration**: when an LLM marks a node ambiguous, there's no measure of *how confident* it should have been. Brier score / ECE over LLM logprobs (where available) would be a publishable addition.
- **No semantic similarity baseline**: Jaccard on bag-of-words is the only matcher. Adding **BERTScore** or **SBERT cosine** as an alternative threshold would let the paper claim robustness across matching regimes.

### Publishable improvement directions

These are the threads with the most "open-source contribution" potential:

1. **Tree-aware evaluation suite** — package `evaluate.py` as a standalone library that takes any two ambiguity trees (JSON schema documented) and emits: greedy F1 (current), Hungarian-matched F1, Zhang–Shasha tree edit distance, path-set F1, and APTED-based normalized similarity. Frame it as the *first reusable benchmark harness for clarification-tree generation*.
2. **Multi-reference evaluation** — collect 2–3 human annotators per story on ~50 stories, release as a benchmark dataset, score systems against the union/intersection/majority of references. Reports Cohen's κ on the annotation itself.
3. **Semantic matchers as a plug-in interface** — refactor `jaccard_match` into a `Matcher` protocol with implementations: `JaccardMatcher`, `SBERTMatcher`, `BERTScoreMatcher`, `LLMJudgeMatcher`. Run the same evaluation under all four and report sensitivity.
4. **Dialogue-level metrics** — bring in the Step 3 post-processed dialogues and score: (a) faithfulness to story (NLI entailment %), (b) clarification efficiency (avg turns to disambiguate), (c) coverage of branches in the tree, (d) Q-quality via reference-free LLM judges (G-Eval-style). This is currently a complete blind spot.
5. **Calibration + cost frontier** — for each model, plot ambiguity-detection F1 vs API cost / latency / token count. This is what a practitioner actually wants and is rarely reported cleanly in this area.
6. **Adversarial / robustness eval** — generate counterfactual stories (entity swaps, coreference perturbations) and measure metric stability. Easy win: shows whether the LLM baselines are pattern-matching surface forms vs. doing real reasoning.
7. **Replace ad-hoc stop-words + prefix matching** — adopt scispaCy / standard NLTK tokenization and report a delta table showing how scores shift, plus an ablation on the 5-char prefix threshold. Makes the methodology defensible.

A practical first PR: introduce `evaluation/matchers.py` (protocol + 2 implementations), `evaluation/aggregator.py` (corpus-level mean/std + paired bootstrap CI), and switch `entity_coverage` from `(r+p)/2` to F1. That alone is enough material for a workshop paper if paired with a release of the annotated reference subset.

---

## LLM backend chain

Priority chain is built by `_build_client` in [run_kg_pipeline_v2.py](run_kg_pipeline_v2.py):

| Mode | Order |
|---|---|
| Default | Gemini → GROQ → OpenRouter |
| `--openrouter-api-key` or `--model openrouter/…` passed | Gemini → OpenRouter (GROQ skipped) |
| `--openrouter-provider NAME` passed | OpenRouter only (Gemini + GROQ skipped entirely) |

The `openrouter_explicit` flag is set when any of: `--openrouter-api-key`, `--model openrouter/…`, or `--openrouter-provider` is supplied. It skips GROQ so placeholder keys in `.env` don't intercept when OpenRouter is the intended backend.

Provider pinning (`--openrouter-provider`) takes precedence: when set, `_build_client` bypasses all other backends and routes exclusively to the named OpenRouter provider. Useful for pinning to DeepSeek, Together, etc. Comma-separated for multiple allowed providers (`--openrouter-provider deepseek,together`).

Two clients are built: a **Flash** client for Step 2, a **Pro** client for Steps 3–4. Models default to:
- `DEFAULT_GEMINI_FLASH_MODEL = "gemini-3-flash-preview"`
- `DEFAULT_GEMINI_PRO_MODEL = "gemini-3.1-pro-preview"`
- `DEFAULT_GROQ_MODELS = ["openai/gpt-oss-120b"]`
- `DEFAULT_OPENROUTER_MODELS = ["nvidia/nemotron-3-super-120b-a12b:free"]`

`OpenRouterLLMClient` ([shared/openrouter_client.py](shared/openrouter_client.py)) is wrapped in `_OpenRouterShim` to match the `generate_text` / `generate_content` interface that `GeminiGroqFallbackClient` exposes.

---

## Credential resolution

Implemented in [shared/env_utils_v2.py](shared/env_utils_v2.py). For each backend, keys/models are gathered in this order (first non-empty wins, deduped):

1. Explicit CLI arg (e.g. `--openrouter-api-key`)
2. Indexed env vars: `<PROVIDER>_API_KEY_1`, `_2`, ...
3. Multiline `.env` block: `<PROVIDER>_API_KEYS={ key1, key2, ... }`
4. Single env var: `<PROVIDER>_API_KEY`

Supported variables:
- Gemini: `GEMINI_API_KEY` / `GEMINI_API_KEY_N` / `GEMINI_API_KEYS`
- GROQ: `GROQ_API_KEY` / `GROQ_API_KEY_N` / `GROQ_API_KEYS`, models via `GROQ_MODEL(S)`
- OpenRouter: `OPENROUTER_API_KEY` / `OPENROUTER_API_KEY_N` / `OPENROUTER_API_KEYS`, models via `OPENROUTER_MODEL(S)`

`.env` is searched in CWD first, then in [config.py](config.py) `ENV_SEARCH_PATHS` (package root).

---

## Output layout

All paths derive from [config.py](config.py); `ensure_output_dirs()` creates them at startup.

```
outputs/
  stories/                                  Step 0
  algo_ambiguity_tree/                      Step 1
  conversational_ambiguity_trees/           Step 2 trees
  conversational_datasets/                  Step 2 dialogues
  tree_visualizations/                      Step 2 ASCII viz
  postprocessed_ambiguity_trees/            Step 3 trees
  postprocessed_datasets/                   Step 3 dialogues
  postprocessed_tree_visualizations/        Step 3 ASCII viz
  collapsed_ambiguity_trees/                Step 4 trees
  collapsed_datasets/                       Step 4 dialogues
  collapsed_tree_visualizations/            Step 4 ASCII viz
  pipeline_logs/                            kg_pipeline_v2_<timestamp>.txt + summary JSON
```

### Summary JSON schema (`kg_pipeline_v2_summary_<timestamp>.json`)

Keyed by story_id. Each entry:

```json
{
  "story_id": "...",
  "steps": { "extract_story": "ok", "step1": "ok", "step2": "ok", "step3": "ok", "step4": "ok" },
  "success": true,
  "elapsed_seconds": 42.1,
  "prior_turns": {
    "requested_k": 2,
    "kept": 1,
    "degraded": 3,
    "relations": {
      "PERFORMS_COMEDY": { "reason": "ok",                   "k_prime": 2, "status": "kept" },
      "WORKED_AS":       { "reason": "no_neutral_edges",     "k_prime": 0, "status": "degraded" },
      "QUESTIONED":      { "reason": "name_leak:Pedro",      "k_prime": 0, "status": "degraded" },
      "SOLD":            { "reason": "judge_resolved",       "k_prime": 0, "status": "degraded" },
      "BORN_IN":         { "reason": "ok",                   "k_prime": 0, "status": "dropped" }
    }
  }
}
```

`reason` values: `ok` (kept), `no_neutral_edges` (Step 2a: no subject-neutral edge existed), `name_leak:<subject>` (Step 2a string guard fired), `judge_resolved` (LLM judge stripped), `no_branch_source_or_empty` (branch matching failed at prepend time). `status`: `kept` (K′>0), `degraded` (K′=0, relation survived), `dropped` (relation removed by dedup / <2-branch trim).

Corpus-level aggregate is printed to the log (not the JSON, to avoid breaking `summary.items()` iteration): `Prior turns : kept K≥1: N, degraded to K=0: M` and `Degrade why : {reason: count, …}`.

---

## Idempotency & skip logic

Each `_stepN_done` predicate validates **structural integrity** — not just file existence:
- Trees: every node has correct `ambiguous` flag, properly typed clarification options, recursive validity of children
- Datasets: every `target_relation` present in tree appears in dialogue list with non-empty turns
- Viz files: contain each relation name as a substring

This means corrupting an output file forces a clean re-run of that step. Validators live at [run_kg_pipeline_v2.py:236-417](run_kg_pipeline_v2.py#L236-L417).

`_step2_done` requires the conversational relations to be a **subset** (`conv_relations ⊆ ambiguous_algo_relations`), not equal — because Step 2 legitimately drops relations: non-ambiguous roots, relations left with `<2` branches after dedup, and (answer-aware) relations whose branches all resolve to the same answer. Requiring equality forced a perpetual re-run whenever any of these were dropped. The `prior_turns_k` stamp is also only checked when dialogues exist (an all-dropped story legitimately has none).

`_step2_done` also checks the stamped `prior_turns_k` against the requested `--prior-turns K` — a K change forces a full Step-2 re-run. **Caveat**: changing the prior-turn *content* (e.g. after the branch-independent generator fix) without changing K is **not** detected — stale K≥1 caches must be manually deleted.

Note: these validators check **structure**, not content. The Step-1 relabel, Step-2 answer-aware question, the bare-name clarification-question rewrite (Steps 2/3/4), the symmetric-pair drop (Step 2 `answers_differ` / Step 4 equivalence), and Step-4 pruning fixes are all **code-only** — they do not invalidate already-cached outputs (labels/questions/clarification phrasing changed, but the schema didn't). Existing `outputs/` artifacts stay stale until their caches are deleted and the pipeline re-run for the affected stories.

---

## Shared utilities

- [shared/gemini_client.py](shared/gemini_client.py) — `GeminiGroqFallbackClient`, key/model rotation, retry logic
- [shared/groq_client.py](shared/groq_client.py) — GROQ HTTP client
- [shared/openrouter_client.py](shared/openrouter_client.py) — OpenRouter HTTP client
- [shared/data_loader.py](shared/data_loader.py) — CoQA loading, story-id ↔ index mapping
- [shared/json_utils.py](shared/json_utils.py) — `load_json`, `save_json`, `extract_json_from_response`
- [shared/tree_visualization.py](shared/tree_visualization.py) — ASCII tree renderer (`write_visualization`)

---

## Conventions

- **v2 files coexist with v1**: `*_v2.py` adds OpenRouter; original files remain for backwards compatibility. New work goes in v2.
- **stdout/stderr are reconfigured to UTF-8** at the top of every entry-point module — preserve this when adding new scripts on Windows.
- **Logs are tee'd**: every `log()` call writes to both console and `pipeline_logs/kg_pipeline_v2_<timestamp>.txt`.
- **Story IDs are strings** throughout, even when numeric. Conversion happens at CoQA-index boundaries only.
- **Tree node schema** differs by stage: Step 1 uses `clarificationOptions` (camelCase), Steps 2–4 use `clarification_options` (snake_case). The validators in `run_kg_pipeline_v2.py` enforce this.

---

## Research & evaluation roadmap (2-month plan)

Context for any work in `evaluation/` going forward.

### Problem framing
The pipeline generates multi-turn clarification dialogues at scale — same format as the human-annotated **Abg-CoQA** dataset ([github.com/MeiqiGuo/AKBC2021-Abg-CoQA](https://github.com/MeiqiGuo/AKBC2021-Abg-CoQA)), but programmatic and scalable to 10⁴–10⁶ examples. Two evaluation directions are on the table.

### Direction #1 — Intrinsic eval (similarity to human gold)
Score the pipeline's output trees against Abg-CoQA's human-annotated dialogues on the same CoQA stories.
- **Strength**: workshop-paper-grade, no compute required, produces PR-able code.
- **Key trap**: "we capture more ambiguity than humans" needs paired precision evidence, otherwise reads as "we generate noise."

### Direction #2 — Extrinsic eval (downstream utility)
Fine-tune a small LM on the pipeline's synthetic data, evaluate on Abg-CoQA test split, compare to baselines, plot a learning curve over training-set size.
- **Strength**: main-conference-grade (EMNLP/ACL Findings, NAACL); the killer "scale matters" plot.
- **Cost**: GPU required, ~5-8 weeks, dependent on Direction #1's metrics existing first.

### Why Direction #1 comes first
Direction #2 *uses* the metrics built in Direction #1 to score downstream models on Abg-CoQA. Direction #1 is therefore a prerequisite, not a competing choice. It is also the only one that yields a PR-able OSS artifact.

### Phase 1 — Weeks 1–3 — `abg-coqa-eval` library + first PR
Build a standalone Abg-CoQA evaluation harness (no compute). Deliverables:
- [ ] `evaluation/abg_coqa_loader.py` — load Abg-CoQA JSON, expose ambiguous-turn iterator
- [ ] `evaluation/schema_bridge.py` — convert pipeline trees ↔ Abg-CoQA flat-dialogue format
- [ ] `evaluation/matchers.py` — `Matcher` protocol + `JaccardMatcher`, `SBERTMatcher`, `BERTScoreMatcher`
- [ ] `evaluation/metrics.py` — Hungarian-assigned option F1, ambiguity-detection P/R/F1, CoQA token-F1 on final answers
- [ ] `evaluation/aggregator.py` — corpus mean/std + paired bootstrap CI
- [ ] `evaluation/run_abg_coqa.py` — CLI that scores any system (KG pipeline, Option B, zero-shot SoTA) against Abg-CoQA dev
- [ ] README with first numbers table covering: KG pipeline, Option B (LLM-only), zero-shot GPT-4 / Claude
- [ ] Open PR upstream to [AKBC2021-Abg-CoQA](https://github.com/MeiqiGuo/AKBC2021-Abg-CoQA) adding an `eval/` directory; parallel release on PyPI + HuggingFace `evaluate`
- [ ] Tag `v0.1.0`

**Phase 1 decision gate**: GPU access available? → branch to Phase 2A. No GPU? → branch to Phase 2B (annotation can run in parallel either way).

### Phase 2 — Weeks 4–6 — pick by resources

#### Phase 2A — GPU available — minimal-viable learning curve (Direction #2)
- [ ] Pick SLM: Qwen-2.5-0.5B or Phi-3-mini (LoRA, single-GPU)
- [ ] Generate training pools: 100 / 1k / 10k / 50k examples from the KG pipeline (CoQA stories disjoint from Abg-CoQA test split — leakage guard)
- [ ] Baselines (same model, same recipe): Abg-CoQA-train only, Option B synthesis only, zero-shot
- [ ] Eval via Phase 1 library — `run_abg_coqa.py --system <ckpt>`
- [ ] Plot learning curve: Abg-CoQA test F1 vs training-set size
- [ ] Publish checkpoints + training recipe on HF Hub

#### Phase 2B — no GPU — 50-story long-context human annotation
- [ ] Write annotation guidelines (mirror Abg-CoQA's protocol for comparability)
- [ ] Recruit 3 annotators (CS grad students / Upwork, ~$500–1000 budget)
- [ ] Annotate 50 of the synthetic 2500-3000-word stories, 2 annotators each
- [ ] Compute Cohen's κ for inter-annotator agreement
- [ ] Release as `<yourname>/long-context-clarification-eval` on HuggingFace Datasets
- [ ] Run KG pipeline + baselines against this set using the Phase 1 harness

If both possible (GPU available AND annotators ready), run in parallel — annotation is async-blocked on humans, training is async-blocked on GPU.

### Phase 3 — Weeks 7–8 — synthesis + writeup
- [ ] Backfill the Phase 2 branch you didn't run
- [ ] Cost-frontier numbers: log token counts during pipeline runs, plot F1 vs $ per 1k generated examples (§8 of paper)
- [ ] Paper draft + arxiv preprint
- [ ] Repo polish: typed code, tests, CI, contribution guide
- [ ] Submit to Papers-With-Code Abg-CoQA leaderboard if none exists

### Things explicitly deferred (>2 months)
- Robustness / adversarial eval (counterfactual story perturbations)
- LLM calibration (Brier / ECE on ambiguity-flag confidence)
- Standalone tree-aware metrics (Zhang–Shasha TED, APTED) — not needed for the Abg-CoQA story

### Headline framing
**Not** "our pipeline captures more ambiguity than humans" (count claim, easy to attack).
**Yes** "our scalable synthesis matches human-annotated quality on Abg-CoQA AND improves a downstream SLM beyond what Abg-CoQA's training set can." (utility claim, falsifiable, supported by the learning-curve plot).

---

## Refinements — schema bridge, ancestor-path turns, and ambiguity-type scope

These refinements were added after the initial roadmap was sketched. They formalize the comparison protocol against Abg-CoQA and the planned `K`-parameterized extension to the pipeline.

### Direction #1 comparison is turn-agnostic and semantic
Abg-CoQA's ambiguous turns occur mid-dialogue (turn n); our pipeline currently produces turn-0 ambiguity. The fair comparison is **not** "match turn position" but "match the ambiguity tuple":

```
(story_id, ambiguous_question_text, clarification_options, final_answer)
```

For each Abg-CoQA dialogue → extract one tuple. For each CoQA story → our pipeline yields N tuples. Match by SBERT cosine on `ambiguous_question_text` above threshold τ, then score `clarification_options` (Hungarian-assigned Jaccard / BERTScore) and `final_answer` (CoQA token-F1).

Report:
- **Recall**: % of Abg-CoQA ambiguities semantically matched by our pipeline
- **Precision**: % of our pipeline's ambiguities that align with an Abg-CoQA ambiguity (surplus precision arm requires LLM-judge or human spot-check)
- **Breakdown by ambiguity type** (see scope table below)

### The K-parameterized pipeline extension (Path β)

`K` = number of unambiguous prior turns prepended to the ambiguous turn.
- `K=0` → current pipeline (ambiguity at turn 0) = Path α
- `K≥1` → new Path β

**Construction rule** (current implementation — `find_shared_context_edges` in [step2a_prior_turns/ancestor_path.py](kg_pipeline/step2a_prior_turns/ancestor_path.py)):

> For each top-level ambiguous relation, generate **one branch-independent set** of K unambiguous Q/A prior turns, drawn from KG edges that name **no competing subject** (no branch key appears as either endpoint), preferring edges off the **shared ancestors of all branches** ("above the fork") and falling back to any other subject-neutral edge (**spread one-per-entity** so no single sibling distractor dominates). Generate the relation's opening question **prior-turn-aware** — it must remain ambiguous *given* these turns, so its referring expression cannot be a demonstrative that coreference would bind to a prior-turn entity. Prepend the same prior turns to every branch, then append the existing ambiguity-and-clarification phase.

The ambiguity-and-clarification phase is structurally unchanged; only the prior turns are new, and they are now identical across branches (genuine shared history).

**Ambiguity preservation is NOT automatic — it is enforced in three layers.** The earlier draft of this section claimed preservation was "automatic by construction" because prior turns are upstream of the fork. That was false in practice: the original `find_ancestor_edges` generated prior turns **per branch**, sourced primarily from the branch entity's *own forward edges*, so they named the disambiguating subject (e.g. "What show is Larry Dunne in?") and the opening question "what does *the comedian* perform?" became resolvable from context. Enforcement now stacks:

1. **Edge selection (structural, Step 2a)** — `find_shared_context_edges` never lets a competing subject **name** appear in an edge endpoint; prefers shared-ancestor edges; falls back to any subject-neutral edge anywhere in the KG (so a degraded relation still gets 1–2 *unrelated* filler facts rather than zero prior turns). The endpoint test is a **word-boundary substring** match (`_mentions_forbidden`), aligned with layer 2: an exact-match-only test would *admit* possessive nodes like `"Albert Einstein's Parents"` (≠ subject `"Albert Einstein"`), let the LLM narrate them, and then have layer 2 nuke the whole set — burning the K budget and forcing K=0 even though genuinely-neutral edges (Beethoven/Edison facts) existed. Matching substrings here makes the selector skip the leak-prone possessives and reach those neutral edges. The fallback also **spreads one edge per distinct source entity** (round-robin) instead of taking the first K edges off the alphabetically-first source — otherwise all K facts pile onto a single sibling entity (`50/50`) that becomes the dominant antecedent the opening question's demonstrative binds to.
2. **Name-leak sanity assertion (structural, Step 2a)** — `_prior_turns_name_subject` in [run_kg_pipeline_v2.py](run_kg_pipeline_v2.py), a word-boundary string check (no LLM) catching a model that volunteers a subject *name* anyway.
3. **Contextual-ambiguity judge (semantic, Step 2b)** — `judge_contextual_ambiguity` in [context_ambiguity_judge.py](kg_pipeline/step2a_prior_turns/context_ambiguity_judge.py), an LLM judge over `(prior_turns, ambiguous_question, competing_subjects)` + story. This catches what layers 1–2 cannot: **indirect** resolution where a prior turn never names a subject but lets a reader infer one (e.g. "the man from Panama" ⇒ Pedro). It **also** flags *distractor capture* — when the opening question's demonstrative/pronoun most naturally binds to a salient entity introduced in the prior turns, **even one that is not a competing subject** (the `50/50` case): the question is then (mis)resolved onto that entity rather than left ambiguous among the competing subjects, and the prior turns may already have answered it. Runs once per relation that has prior turns, in `run_step2b` (where the phrased opening question exists). Conservative — verdict defaults to *ambiguous* on any parse/LLM failure, and only `"resolved"` triggers action.

Any layer firing → the relation's prior turns are stripped and it **degrades to K=0** (genuine turn-0 ambiguity), rather than emitting a context-answerable "ambiguous" turn. Remaining scope limits: layers guard the *top-level* opening ambiguity only (not nested clarifications), and protect against subject leak, not answer leak. Alias surface forms ("Mr. Dunne" for node "Larry Dunne") can still evade layer 2's exact-node string match, but layer 3 will usually catch the resulting inference.

**Edge cases**:
- No subject-neutral edge exists anywhere in the graph for a relation → degenerates to `K=0` (`reason: no_neutral_edges`). With the word-boundary endpoint filter the selector now reaches unrelated filler edges, so this is rarer — it fires only when *every* KG edge names a competing subject.
- LLM volunteers a competing subject name despite neutral edge selection → `_prior_turns_name_subject` regex fires → K=0 (`reason: name_leak:<subject>`). Far less common now that the selector skips possessive endpoints that contain a subject name rather than handing them to the LLM.
- Prior turns exist but indirectly resolve the ambiguity (e.g. via cultural inference) → LLM judge fires → K=0 (`reason: judge_resolved`)
- After dedup, a relation is left with <2 branches → `status: dropped` (relation removed entirely)
- Effective K′ may be less than requested K when fewer than K neutral edges exist in the graph — `find_shared_context_edges` returns what it can, up to `k`

### Engineering — module `kg_pipeline/step2a_prior_turns/` (implemented)

Prior-turn generation runs as **Step 2a**, before the ambiguity dialogue (Step 2b). Actual modules:
- [reverse_adjacency.py](kg_pipeline/step2a_prior_turns/reverse_adjacency.py) — `build_reverse_graph`: invert `source→[[target,relation]]` to `target→[(source,relation)]`.
- [ancestor_path.py](kg_pipeline/step2a_prior_turns/ancestor_path.py) — `find_shared_context_edges(forward_graph, reverse_graph, competing_subjects, k, exclude_relation)`: the branch-independent, subject-neutral edge selector described above (shared-ancestors-first, then any neutral edge spread one-per-distinct-entity via `_emit_one_forward`). `find_ancestor_edges` is the superseded per-branch version, kept but no longer called.
- [prior_turns.py](kg_pipeline/step2a_prior_turns/prior_turns.py) — `generate_prior_turns_for_relation(llm_client, story_text, edges)`: one Q/A turn pair per edge via the Step-2a prompt templates.
- [context_ambiguity_judge.py](kg_pipeline/step2a_prior_turns/context_ambiguity_judge.py) — `judge_contextual_ambiguity(llm_client, story_text, prior_turns, ambiguous_question, competing_subjects)`: the semantic judge (layer 3 above). Returns `(still_ambiguous, reason)`; conservative `True` on any failure.
- Orchestration in [run_kg_pipeline_v2.py](run_kg_pipeline_v2.py): `run_step2a` builds `{relation: {branch_source: turns}}` (same turns for every branch), runs the `_prior_turns_name_subject` sanity assertion, degrades to K=0 on failure or when no neutral edge exists. `run_step2b` threads that map into `run_story_pipeline(prior_turns_by_relation=…)` so the answer-aware opening question is generated **prior-turn-aware** (→ `build_question_bank_llm` → `llm_initial_question_aware(prior_turns=…)`); it then runs the contextual-ambiguity judge per relation, strips prior turns (→ K=0) on a `"resolved"` verdict, and prepends surviving turns + stamps `prior_turns_k` / `prior_turns_count` onto each dialogue record.
- Skip-logic: `_step2_done(story_id, K)` re-runs Step 2 when the stamped `prior_turns_k` differs from the requested K. **Caveat:** changing the prior-turn *content* (as this fix does) without changing K is **not** detected by the structural skip-check — stale K≥1 caches must be deleted manually to pick up the new turns.

### Ambiguity-type scope vs Abg-CoQA

Abg-CoQA's manual taxonomy (Table 2 of the paper):

| Abg-CoQA type | Share | Captured by KG pipeline? | Reason |
|---|---|---|---|
| **Coreference resolution** | 49% | ✅ Yes | KG has both candidate entities as distinct nodes sharing a relation — exact match to our detection pattern |
| **Time-dependency** | 23% | ❌ No | Static KG lacks temporal scope on edges; "before/after event E" not modeled |
| **Answer types** | 16% | ⚠️ Partial | Captured when KG has parallel edges of different granularities (type-of vs instance-of) from one source; not captured for pure lexical scope ambiguity |
| **Event references** | 12% | ✅ Yes | Agent ambiguity on an event = multiple sources for one relation — our exact pattern |

**Estimated coverage**: ~65–70% of Abg-CoQA's ambiguity distribution (49% + 12% + ~8% partial).

**Paper framing of this scope**: "Our KG-grounded synthesis structurally targets the referential / agent-disambiguation subclass of clarification-needing dialogues (~70% of Abg-CoQA's distribution). Time-dependency and pure-lexical scope ambiguities require temporal or sentential semantics not modeled by a static KG, and are left to future work."

This is a **clear contribution boundary** — own it up-front rather than have a reviewer flag it.

### Three-level metric design (Direction #1)

Intrinsic evaluation against Abg-CoQA decomposes into three levels. Always report all three — Level 2 in isolation is misleading because it conditions on Level-1 TPs.

| Level | Name | Unit | What it catches |
|---|---|---|---|
| 1 | **Detection F1** | story-level binary (did pipeline fire where humans did) | gross coverage gaps |
| 2 | **Alignment F1** | tuple-level semantic (given both fired, do they agree) | wrong-relation flagging |
| 3 | **Surplus precision** | per pipeline-only tuple (no human match) | the "captures more" claim |

Decomposition of overall recall: `overall_recall = Level-1 recall × Level-2 conditional recall`.

Stratify Levels 1 and 2 by the Abg-CoQA 4-class taxonomy (coref / event-ref / answer-types / time-dependency). The time-dependency row is structurally out of scope (static KG) — exclude from in-scope reporting, surface as scope-boundary callout only.

### Surplus precision (Level 3) — LLM-judge with human calibration

Level 3 has no ground truth by definition (these are ambiguities Abg-CoQA annotators did *not* flag). Use a calibrated LLM-judge — the standard playbook from G-Eval / AlpacaEval / MT-Bench.

#### Step 1 — rubric prompt (lock once, version-control, include in paper appendix)

```
You are evaluating whether a question is genuinely ambiguous given the story.

A question is GENUINELY AMBIGUOUS if:
1. Reading the story, multiple distinct entities/relations could be the referent
2. A reasonable reader could not pick the intended referent without asking back
3. The proposed clarification options ARE the actual competing referents in the story

A question is NOT AMBIGUOUS if:
1. The story makes the referent unambiguous via context
2. The clarification options are spurious (entities not actually competing for the referent)
3. The question is vague / underspecified but not multi-referent

Story: {story}
Question: {question}
Clarification options: {options}

Output JSON: { "verdict": "ambiguous" | "not_ambiguous", "reason": "..." }
```

The rubric must: be **story-grounded** (judge sees the CoQA story), explicitly **reject vague-but-not-ambiguous**, and explicitly **reject spurious clarifications**.

#### Step 2 — human-label 100 samples
- Sample 100 surplus tuples uniformly from Level-3 candidates
- Recruit 2 annotators (CS background, ~$50–100 budget total)
- Each annotator labels all 100 with the same rubric used by the LLM
- Compute inter-annotator Cohen's κ — task is well-defined iff κ ≥ 0.6

#### Step 3 — calibrate the LLM judge on the same 100 samples
- Run the LLM judge (Claude / GPT-4 / Gemini Pro) on the human-labeled 100
- Compute LLM-vs-human Cohen's κ
- Iterate the rubric on this small sample if κ < 0.6 — do not scale until calibration passes

#### Step 4 — scale the calibrated LLM judge
- Once κ ≥ 0.6, run the judge over the **full** Level-3 surplus population
- Optional upgrade: ensemble 2–3 LLM judges (different vendors) and report majority-vote precision to address the "self-evaluation" critique

#### Step 5 — report three numbers
1. **LLM-judged surplus precision** — over the full Level-3 population
2. **Human-judged surplus precision** — over the 100-sample subset, with 95% CI
3. **LLM-vs-human Cohen's κ** — the trust score that validates #1

This is the defensible structure: scalable LLM judgment, validated by humans on a held-out slice.

**Calibrate before scaling**: do not run the judge over thousands of surplus tuples until the 100-sample human calibration passes. A broken rubric wastes API budget.

### Refined experimental matrix (post-refinement)

| Pipeline config | Direction #1 (intrinsic vs Abg-CoQA) | Direction #2 (downstream training) |
|---|---|---|
| `K=0` (α, current) | Baseline numbers | Baseline training data |
| `K=2` (β) | Same intrinsic numbers (ambig turn semantics unchanged) | Mid-multi-turn training |
| `K=4` (β) | Same intrinsic numbers | Full multi-turn training |
| `K=4` + Step 4 collapse | Same intrinsic numbers | **Strongest training data** |

Note: intrinsic numbers (Direction #1) are *invariant to K* because comparison is on ambiguous-turn semantics, not prior context. K matters only for Direction #2 downstream training.

### Cost optimization — free-tier strategy for the 741-story Abg-CoQA train run

Pipeline LLM-call cost per story: ~15–60 calls (Step 2 ~10–50, Step 3 ~3–10, Step 4 ~1–5). 741 stories ≈ 10k–45k calls.

| Backend | Free quota | Use for |
|---|---|---|
| OpenRouter `:free` models | rate-limited, unlimited total | Primary — Steps 2/3/4 |
| Gemini Flash | 1500 req/day per key | Step 2 (Flash tier) |
| GROQ | ~30 req/min, 14.4k/day per key | Step 2 fallback |

**Operational moves**:
- 5–10 OpenRouter keys + 3–5 Gemini keys in `.env` as multi-key blocks (`env_utils_v2` already parses these)
- `GeminiGroqFallbackClient` rotates on rate-limit errors
- Idempotent skip-checks let the batch resume freely on interruption
- Target: 741-story full run at **$0** cost over 1–2 days wall-clock

**Staged scale-up**: 5 (smoke) → 50 (pilot, first numbers table) → 200 (stable CI) → 741 (headline number).

### Updated Phase timeline (replaces earlier Phase 1 / 2 / 3)

#### Phase 0.5 — week 0–1 — schema analysis
- [ ] `evaluation/abg_coqa_analyzer.py` — turn-position histogram + 50-sample ambiguity-type coding of Abg-CoQA train
- [ ] `evaluation/unified_schema.py` — common tuple extractor for both datasets
- [ ] Decision: confirm structural-ambiguity overlap size before committing to Phase 1

#### Phase 1 — weeks 2–4 — eval library + first numbers
- [ ] Build semantic-comparison eval (loader, schema_bridge, matchers, metrics, aggregator, CLI)
- [ ] Run pipeline at `K=0` on 50 stories → first numbers table
- [ ] Background: free-tier batch on full 741 Abg-CoQA train stories
- [ ] Open PR upstream + HF `evaluate` release + tag `v0.1.0`

#### Phase 1.5 — weeks 5–6 — K-parameterized prior turns (β)
- [x] Built `kg_pipeline/step2a_prior_turns/` (branch-independent generator + LLM judge) — implemented
- [x] `--prior-turns K` flag wired into main pipeline; default K=2 — implemented
- [ ] Regenerate dataset at `K=2`, `K=4` on stories where `K=0` already ran (delete Step-2–4 caches first)
- [ ] Sanity check: intrinsic numbers unchanged across K

#### Phase 2 — weeks 7–8 — Direction #2 (if GPU) OR annotation (if not)
- [ ] **GPU branch**: SLM fine-tune at each K, learning curve, complementarity table on Abg-CoQA test
- [ ] **No-GPU branch**: 50-story long-context human annotation
- [ ] Cost-frontier numbers (token logs from existing runs)
- [ ] Paper draft + repo polish
