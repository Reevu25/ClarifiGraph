# Un-abg-dialogueGen

A generator for **unambiguous** multi-turn clarification dialogues — the deliberate
*complement* of the ambiguous `kg_pipeline`. Its purpose is to supply the missing half of a
**balanced A1 evaluation set**: the LLM-as-Judge study found the pipeline produces ~all-ambiguous
dialogues (A1 ≈ 42 ambiguous / 5 unambiguous / 3 vague), so there were too few *unambiguous*
examples to measure whether the judge (and the rubric) can actually **recognize non-ambiguity**.
This pipeline builds those examples on demand, from the same CoQA story graphs.

## The core idea — invert the ambiguity signal

`kg_pipeline`'s Step 1 (`_find_ambiguous_relations`) flags a relation as **ambiguous** when it
appears under **more than one source node** — "what is the R?" then can't tell which source is
meant. We invert that one signal:

| `sources_per_relation[R]` | kg_pipeline | Un-abg |
|---|---|---|
| `== 1` (single source) | ignored | **intrinsic** candidate — one referent by construction |
| `> 1` (multi source) | the ambiguous case | **context-resolved** candidate — pin one source with priors |

So the two produce disjoint, complementary corpora from the *same* graphs.

## Two flavors (both gold A1 = unambiguous)

- **intrinsic** — relation with exactly one source `S` and a single target. "What is S's R?" has
  one answer. Gold: `A1=unambiguous, A2=no, B1=correct`.
- **context-resolved** — a *structurally ambiguous* multi-source relation, but we nominate one
  source `S1` and let the **prior turns** pin it. It *looks* ambiguous; only context saves it — the
  adversarially-hard case for a judge. Gold: `A1=unambiguous, A2=yes, B1=correct`.

Because the examples are **constructed**, each ships with a `gold` block — so the judge can be
scored against gold with **no human annotation** (a self-contained A1 confusion matrix).

## The grounding (how we *guarantee* unambiguity)

Two layers — a structural prune, then an LLM backstop:

1. **Structural prune — invert `find_shared_context_edges`.** That function forbids *every*
   competing subject in the prior turns to *keep* ambiguity. `select_context_edges`
   ([step2_dialogue_generation/context_edges.py](step2_dialogue_generation/context_edges.py)) inverts it:
   - context-resolved: forbid all competitors **except** `S1`, and prefer `S1`'s own forward edges,
     so coreference binds a later anaphor ("what is *its* R?") to `S1`.
   - intrinsic: gather `S`'s forward siblings so `S` is the salient antecedent.
   - **both: prune any prior-turn edge whose relation is multi-source**, so a filler fact can never
     itself reintroduce an ambiguous relation. This is the "KG pruning" that keeps priors clean.
2. **LLM validation — invert `judge_contextual_ambiguity`.**
   `judge_genuine_unambiguity` ([step3_validation/genuine_unambiguity_judge.py](step3_validation/genuine_unambiguity_judge.py))
   confirms exactly **one** referent given story + priors + query. **Strict**: any parse/LLM failure
   returns *ambiguous → drop*, so shipped samples are LLM-confirmed unambiguous (precision over recall,
   the opposite default from the ambiguous pipeline).

## Difficulty gradient (tagged per sample)

- **easy** — the query **names** the subject → trivially unambiguous.
- **hard** — the query is **anaphoric** ("it/they/that one"); the referent is fixed only by the
  prior turns. `A2=yes`. This is where a judge is expected to slip.

`--difficulty mix` assigns difficulty **independently of flavor** (keyed on `story_index + slot`,
not slot alone), so all four flavor × difficulty cells fill roughly equally — including the
adversarial `context_resolved / hard`. (Keying on slot alone would tie every intrinsic → hard and
every context → easy, leaving that cell empty.) A hard item is only emitted when the priors actually
**name** its subject; otherwise it's skipped and the orchestrator backfills a pinnable candidate,
so `A2=yes` is always earned.

## Stages

| Stage | Module | LLM? | Output |
|---|---|---|---|
| 1' select | [step1_unamb_selection/select.py](step1_unamb_selection/select.py) | no | `outputs_unabg/unamb_selection/` |
| 2' generate | [step2_dialogue_generation/](step2_dialogue_generation/) | yes | (records) |
| 3' validate | [step3_validation/](step3_validation/) | yes | `outputs_unabg/unamb_datasets/` |

Reuses (imported, not copied): `shared/*` clients, `config.py`, and from `kg_pipeline`
`build_reverse_graph`, `find_ancestor_edges` / `_mentions_forbidden`,
`generate_prior_turns_for_relation`, and the backend chain `run_kg_pipeline_v2._build_client`.

## Output schema (`outputs_unabg/unamb_datasets/unamb_dataset_<id>.json`)

Mirrors kg_pipeline's collapsed-dataset schema so the existing tasks-builder + judge read it
unchanged, plus construction metadata:

```json
{ "story_id": "...", "target_relation": "R", "ambiguous": false,
  "flavor": "intrinsic" | "context_resolved",
  "difficulty": "easy" | "hard",
  "ambiguous_user_question": "<query>",   // key name kept for the tasks-builder
  "clarification_question": "",            // empty -> C* criteria auto-NA downstream
  "branches": [ { "reply": "", "ambiguous": false,
                  "final_answer": "<direct answer>",
                  "prior_turns": [ {"speaker":"user","text":"..."}, ... ] } ],
  "gold": { "a1": "unambiguous", "a2": "yes"|"no", "b1": "correct" },
  "meta": { "subject": "...", "target": "...", "competing_subjects": [...],
            "context_edges": [...] },
  "validation": { "verdict": "unambiguous", "reason": "..." } }
```

`outputs_unabg/` is **git-ignored** (like `outputs/`); the evaluation artifacts are built on the
`Evaluation` branch from these on-disk outputs.

### What each output folder contains

```
outputs_unabg/
  stories/                 story_<id>.txt              raw CoQA story text (Step 0)
  unamb_selection/         unamb_selection_<id>.json   Step 1' candidates (flavor/subject/target/competitors)
  unamb_datasets/          unamb_dataset_<id>.json     THE dataset — one list of records per story (schema above)
  unamb_visualizations/    unamb_viz_<id>.txt          per-story ordered transcript
                           unamb_viz_ALL.txt           all stories, combined (text)
                           unamb_viz_ALL.html          all stories, combined (open in a browser)
  pipeline_logs/           unabg_pipeline_<ts>.txt      run log
                           unabg_pipeline_summary_<ts>.json   per-story counts (flavor/difficulty/validation)
```

The **`unamb_datasets/`** files are the deliverable consumed by the balanced-eval tasks-builder.

## CLI (parity with run_kg_pipeline_v2 + the flavor dial)

```
python -m <pkg>.run_unabg_pipeline \
  --graph Abg-CoQA-Final_Qwen_3.7_Max/coqa_abg_kg.json \
  --story-ids 3hwr...,32at... \
  --dialogues-per-story 2 --max-samples 50 \
  --flavor both --intrinsic-ratio 0.5 --difficulty mix \
  --prior-turns 2 \
  --model openrouter/<model-id>
```

- `--flavor {intrinsic,context,both}` and **`--intrinsic-ratio FLOAT`** — the dial. The generator
  **backfills**: if context-resolved is scarce or its validation drops too many, it tops up from
  intrinsic to still hit the target count. Set `--intrinsic-ratio 1.0` (or `--flavor intrinsic`)
  to lean entirely on intrinsic.
- `--dialogues-per-story N` (min 2) and `--max-samples N` (global cap).
- `--difficulty {easy,hard,mix}`.
- Backend flags identical to run_kg_pipeline_v2 (`--model openrouter/…`, `--openrouter-*`, Gemini,
  GROQ). Idempotent per story (skips a story whose `unamb_dataset_<id>.json` already validates).

## Reviewing the output (visualizer)

Renders each dialogue as an ordered transcript — **prior turns → query → answer → why it's
unambiguous** — grouped by story, with flavor/difficulty/gold labels. Emits plain text (per story
+ combined) **and** a single browser-openable HTML.

```
python -m <pkg>.unabg_pipeline.visualize                      # all stories -> txt + html
python -m <pkg>.unabg_pipeline.visualize --story-ids 3hw... --print   # subset, also to console
```

Outputs to `outputs_unabg/unamb_visualizations/` (`unamb_viz_ALL.html` is the one to open).
A committed snapshot of a full 50-sample run is checked in at
[sample_visualization.html](sample_visualization.html) — **open it directly in a browser** to see
every dialogue without running anything.

## Worked examples (from a real deepseek run)

- **intrinsic / hard** — `ACTED_AS_REGENT → Prince Regent`. Priors establish the Prince Regent;
  query *"For whom did **he** serve as regent?"* → "he" = Prince Regent (pinned by priors). Gold
  A1=unambiguous, **A2=yes**.
- **context-resolved / hard** (the adversarial cell) — `HOSTED_AT` has sources {PGA Championship,
  Ryder Cup} (both "hosted at" a venue). Priors pin the PGA Championship; query *"Where was **that
  tournament** held?"* → that tournament = PGA Championship, resolving a structurally-ambiguous
  relation. Gold A1=unambiguous, **A2=yes**. A judge that ignores the priors would wrongly call it
  ambiguous — exactly the capability under test. (Same relations appear as *ambiguous* items in the
  eval set, giving matched ambiguous/unambiguous pairs.)

## Results — latest run (25 stories, deepseek-v4-pro, `--intrinsic-ratio 0.5 --difficulty mix`)

**50 samples, all validated unambiguous.** Balanced 2×2 (flavor × difficulty):

| | easy | hard | total |
|---|---|---|---|
| **intrinsic** | 13 | 14 | 27 |
| **context_resolved** | 12 | 11 | 23 |
| **total** | 25 | 25 | **50** |

gold A2: 25 `yes` (all hard) / 25 `no` (all easy). Only **4** validation drops across the run — the
structural pruning does most of the work; the LLM judge backstops the rest.

## Integration → balanced eval (on the `Evaluation` branch)

`outputs_unabg/unamb_datasets/` survives the branch switch (git-ignored, on disk). On `Evaluation`,
a tasks-builder merges ~50 of these with a 50-subsample of the existing ambiguous `tasks.json` into
a 100-sample `tasks_balanced.json`; the LLM judge then scores A1/A2/B1 and we report the A1
confusion matrix vs `gold`, stratified by `flavor`/`difficulty`.
