# ClarifiGraph — Pipeline Runbook (step-by-step commands)

A direct command reference for scaling the dataset, end to end: **(0) pre-preparation**
(select + annotate + combine the next batch of story ids, branch `KG_Gen`) → **(1) KG
extraction** (OIE → per-story graph, branch `KG_Gen`) → **(2) Abg dialogue generation**
(→ `outputs/collapsed_datasets/`) → **(3) build training data + train ModernBERT on Kaggle +
record metrics** (branch `Evaluation`).

**Where the loop is NOT automatable:** Stage 0's annotation step requires a human to read each
new story and judge whether its ambiguity is temporal — this cannot be done by an LLM run
unsupervised (see Stage 0 below). Everything else (0's select/combine, 1, 2, 3) is a command
sequence that can be run and verified end-to-end without stopping for input.

---

## Stage 0 — Pre-preparation: select the next batch of story ids · branch `KG_Gen`

### What it does
Turns the 628-story ambiguous pool (`coqa_abg_ambiguous_stories.json`) into the next chunk of
the **MAIN combined id list** (`pre_preparation/story_ids_batch_combined_no.txt`) that Stage 1
consumes via `--limit`. Three sub-steps, run in order, **with a human checkpoint in the
middle**:

1. **Select** (`pre_preparation/scaling_select_batch.py`, automatable) — reproducibly samples
   the next batch from the pool, excluding everything already selected in prior batches
   (`seed=42`, guarded against double-appending). Appends plain story ids (**no temporal marker
   yet**) to the two annotator files, `story_ids_batch_subham.txt` / `story_ids_batch_reevu.txt`,
   split evenly.
2. **Annotate — HUMAN TASK, not automatable.** Each newly-appended id needs a
   ` : yes` (temporal ambiguity — "before/after event E" — not modeled by the static KG, so
   excluded) or ` : no` (non-temporal — usable) marker, decided by **reading the story**. This is
   a judgment call the user (+ Reevu) makes — **do not guess-fill these markers**; if asked to
   run Stage 0 through to completion and the annotator files still have unmarked rows, stop
   here and tell the user annotation is needed before continuing.
3. **Combine** (`pre_preparation/combine_batch.py --batch N`, automatable **once step 2 is
   done**) — takes that batch's newly-annotated rows, keeps only the **non-temporal** (` : no`)
   ones, appends them to the growing MAIN list, and records the batch as merged in
   `batches.json`. Guarded: refuses to run on a not-fully-annotated or already-combined batch.
4. **Sync the MAIN list to `Evaluation`, every time step 3 runs.** `pre_preparation/` is tracked
   **only** on `KG_Gen` — Stage 3's `make_scale_ids.py` (which slices this same list to build a
   scale checkpoint's training data) runs on the `Evaluation` branch and keeps its **own**
   committed copy at `Evaluation/Phase 1/Labelling Setup/story_ids_batch_combined_no.txt` rather
   than reading `KG_Gen`'s git history at runtime (fragile — breaks across a future branch merge).
   That copy goes stale the moment step 3 adds ids here, so **after every combine**, on
   `Evaluation`:
   ```bash
   git checkout KG_Gen -- pre_preparation/story_ids_batch_combined_no.txt   # or: git show KG_Gen:pre_preparation/story_ids_batch_combined_no.txt > "Evaluation/Phase 1/Labelling Setup/story_ids_batch_combined_no.txt"
   git add "Evaluation/Phase 1/Labelling Setup/story_ids_batch_combined_no.txt"
   git commit -m "sync master id list from KG_Gen (N ids)"
   git push origin Evaluation
   ```
   (First form only works while `Evaluation` is checked out and `KG_Gen` is a valid ref in this
   same repo; the `git show > file` form works regardless of which branch is currently checked
   out.) Skipping this doesn't break anything silently — `make_scale_ids.py` just slices a
   **stale** list, so a "scale 250" checkpoint could quietly select the wrong 250 ids. Always
   `wc -l` both copies and diff them before trusting a scale-checkpoint run.

### Current state
- **628** total ambiguous stories in the pool.
- **350** selected + annotated so far (batch 1: 75/annotator; batch 2: 100/annotator — both
  **combined** into MAIN, `batches.json` → `"combined_into_main": [1, 2]`).
- **306** non-temporal ids in the MAIN list, ready for Stage 1 **right now**, no further Stage-0
  work needed to reach `--limit` up to 306.
- **278** stories not yet selected for any batch. Scaling **past 306 attempted** requires a new
  batch-3: run `scaling_select_batch.py` (bump `SEED`/`N_PER` at the top if changing batch size),
  add its size to `batches.json`'s `per_annotator_sizes`, **pause for human annotation**, then
  `combine_batch.py --batch 3`.

### Verify before starting Stage 1
```bash
wc -l pre_preparation/story_ids_batch_combined_no.txt   # how many ids are ready
python3 -c "import json; print(json.load(open('pre_preparation/batches.json'))['combined_into_main'])"
```

---

## Stage 1 — KG extraction (OIE) · branch `KG_Gen`

### What it does
`run.py` reads story text, runs coref → triple extraction → entity/relation
canonicalization, and writes an **adjacency-list KG per story**, incrementally, to
`<output-dir>/coqa_abg_kg.json`. Resumable: it **skips any story id already in that file**
and saves after every story, so an interrupted run just continues.

### Prerequisites (once)
- Be on the **KG_Gen** branch (its `run.py` + `oie_pipeline/` don't exist on `Evaluation`):
  - `git checkout KG_Gen`  *(the `Abg-CoQA-*` output dirs are untracked and carry across the switch, so resume still sees the 100 done)*, **or** use a worktree:
    `git worktree add ../ClarifiGraph-kggen-wt KG_Gen` and run from there.
- Activate the venv with the OIE deps: `pip install -r requirements-oie.txt`.
- `.env` in the repo root with:
  - `OPENROUTER_API_KEY=...`
  - `NEO4J_URI=...`  `NEO4J_USERNAME=neo4j`  `NEO4J_PASSWORD=...`
  - A **live Neo4j** must be reachable (the run aborts on a failed connection).
- Default model is `qwen/qwen3.7-max` (same as the existing 100). Keep it for a consistent dataset.

### Preflight — verify creds + model BEFORE running (saves a burned run)
```powershell
python preflight.py --model qwen/qwen3.7-max
```
Checks, in order: (1) Neo4j reachable + auth, (2) OpenRouter key valid (`GET /key`),
(3) the model answers a 1-token completion. Exit 0 = safe to run. Common failures:
- **`401 User not found`** on the key → the OpenRouter key is **revoked/unknown**; make a new one
  at <https://openrouter.ai/keys> and update `OPENROUTER_API_KEY` in `.env`. (Old committed keys get
  rotated — see README warning.) This is a **key** error, not a model error.
- **`404`** on the model → the slug doesn't exist on OpenRouter; check <https://openrouter.ai/models>.
- **Neo4j auth error** → note this Aura instance's username is the **instance id** (`710a5292`), not `neo4j`.

### Command template
```powershell
python run.py `
  --input coqa_abg_ambiguous_stories.json `
  --ids-file <IDS_FILE> `
  --model "qwen/qwen3.7-max" `
  --output-dir Abg-CoQA-Final_Qwen_3.7_Max `
  --limit <N>
```
- `--ids-file` — which stories (one id per line). The loader uses the **whole line** as the id, so feed a **plain-id** file (the CURRENT / MAIN combined files are plain). Do **not** point it at an annotator file (`story_ids_batch_subham/reevu.txt`) — those carry ` : yes/no` markers that would break the id match.
- `--output-dir` — keep `Abg-CoQA-Final_Qwen_3.7_Max` so the KG file **grows** and resume skips the 100 done.
- `--limit N` — caps to the first N ids of the file; already-done ones are skipped inside. Raise N by 50 to advance a batch.
- Optional: `--visualize` (HTML graph per story), `--sleep 2` (rate-limit cooldown between stories), `--free` (model free tier).

### Current state (2026-08-07)
- **150 extracted** — MAIN[:150] (Qwen 3.7 Max) in `Abg-CoQA-Final_Qwen_3.7_Max/coqa_abg_kg.json`
  and `outputs/collapsed_datasets/` (150 files; 127 non-empty/"working" — see Stage 3).
- **156 remaining in the already-combined MAIN list** — MAIN[150:306], ready to extract with no
  further Stage-0 work (see Stage 0's "Current state").
- Scaling **past attempted 306** needs a new Stage-0 batch first (278 stories not yet selected).

### Run in chunks of 50 — chosen scheme: MAIN list + increasing `--limit`
Feed the **MAIN** combined list (306 ids) and raise `--limit` by 50 each run. Because the loader
takes the first N ids in file order and skips already-done ones, this **auto-backfills the 31
batch-1 leftovers first** (they sit at MAIN[100:131]) and then flows straight into batch-2 — no
separate leftover step, no need for the per-batch CURRENT file here.

`IDS_FILE = pre_preparation/story_ids_batch_combined_no.txt` (306 ids). Output dir unchanged.
```powershell
# next 50  -> MAIN[100:150] = 31 batch-1 leftovers + 19 batch-2   (100 done are skipped)
python run.py --input coqa_abg_ambiguous_stories.json --ids-file pre_preparation/story_ids_batch_combined_no.txt --model "qwen/qwen3.7-max" --output-dir Abg-CoQA-Final_Qwen_3.7_Max --limit 150
python run.py ... --limit 200   # next 50  -> MAIN[150:200]
python run.py ... --limit 250   # next 50  -> MAIN[200:250]
python run.py ... --limit 300   # next 50  -> MAIN[250:300]
python run.py ... --limit 306   # last 6   -> MAIN[300:306]  (whole combined set done)
```
*(Verified: `--limit 150` selects MAIN[:150], skips the 100 done, runs exactly MAIN[100:150] = 50 new.)*

> Note: with this MAIN-list scheme the per-batch **CURRENT** file
> (`story_ids_batch_combined_no_current_2.txt`) is **not used for extraction** — kept for now in
> case a per-batch-only run is needed later (e.g. re-running just one batch under a different model).

### Verify progress
```powershell
python -c "import json; d=json.load(open(r'Abg-CoQA-Final_Qwen_3.7_Max/coqa_abg_kg.json',encoding='utf-8')); ok=[k for k,v in d.items() if not (isinstance(v,dict) and v.get('error'))]; print('stories:',len(d),'| ok:',len(ok),'| errored:',len(d)-len(ok))"
```

---

## Stage 2 — Abg dialogue generation (`run_kg_pipeline_v2.py`, Steps 1–4)

### What it does
Takes the Stage-1 KG adjacency-list graph (`coqa_abg_kg.json`) and runs the 4-step ambiguity
clarification pipeline → `outputs/`:
Step 1 ambiguity detection (algo, no LLM) → Step 2 dialogue generation → Step 3 post-processing →
Step 4 false-positive collapse. **Idempotent per story** (each step has a `_stepN_done` skip check),
so re-running processes only stories not already in `outputs/` and is interruptible/resumable.

### Where it runs (no branch switch needed)
The `abg_dialogueGen` package (`run_kg_pipeline_v2.py`, `config.py`, `kg_pipeline/`, `shared/`) is
already present **untracked** in the working dir (persists across checkouts), so run it in place.
It uses **relative imports**, so invoke it as a module **from the PARENT dir** (`Github_Projects/`),
where the checkout is the package `ClarifiGraph`. Use **venv2** (the Gemini/LLM env).

### Preflight (key + model; ignore the Neo4j line — not used in Stage 2)
```powershell
cd "C:\Users\Subham Anand\Desktop\Github_Projects\ClarifiGraph"
python preflight.py --model deepseek/deepseek-v4-pro
```

### Command (incremental — all stories in the graph, done ones skipped)
```powershell
cd "C:\Users\Subham Anand\Desktop\Github_Projects"          # PARENT of the repo
& "ClarifiGraph\venv2\Scripts\Activate.ps1"                 # abg_dialogueGen env
python -m ClarifiGraph.run_kg_pipeline_v2 `
  --graph ClarifiGraph/Abg-CoQA-Final_Qwen_3.7_Max/coqa_abg_kg.json `
  --openrouter-provider deepseek `
  --openrouter-model deepseek/deepseek-v4-pro
```
- **No `--story-ids`** ⇒ every story in the graph (150); the ~101 already in `outputs/` skip, so it
  works through the **~49 new** ones. (Add `--story-ids id1,id2` to force a subset / pace in chunks.)
- `--openrouter-provider deepseek` routes **exclusively** to OpenRouter/DeepSeek (Gemini + GROQ
  skipped), so only `OPENROUTER_API_KEY` (in `.env`) is needed — matches the June run that made
  `outputs_1st50`.
- `--prior-turns` defaults to **K=2** (the existing cache is K=2 — keep it, or a change forces full
  Step-2 re-runs). `--skip-step1..4` to bypass a step.
- The 1 errored graph story (`3vben272…`) has no adjacency list and just no-ops in Step 1.

### Runtime & resume
Each new story runs multiple LLM calls across Steps 2–4 (order of minutes/story), so ~49 new stories
is a long run — but it saves per story and skips completed ones, so `Ctrl+C` and re-run the same
command to continue.

### Outputs (final training data)
`outputs/collapsed_datasets/` is the Step-4 (final) dataset; `outputs/postprocessed_datasets/` is
Step-3; per-step trees + ASCII visualizations alongside; run log in `outputs/pipeline_logs/`.

---

## Stage 3 — Scale the ambiguity-detection training run · branch `Evaluation`

### What it does
Turns Stage 2's growing `outputs/collapsed_datasets/` into a new **scale checkpoint** of the
ModernBERT ambiguity-detection experiment: builds matched synthetic (V1) + real-Abg-CoQA
training data from **exactly the first N attempted stories**, uploads to the Kaggle scaling
dataset, runs the config × 5-seed grid, and records the result in **two** places — the
narrative ledger (`RESULTS_EXP.md`) and the cumulative scaling table (`SCALING_CURVE.md`).

**No data is ever copied for this.** `outputs/collapsed_datasets/` is a single, live,
append-only directory — one `collapsed_dataset_<story_id>.json` file per story, written once
and never pruned or rewritten, and (being untracked) it's present unchanged **regardless of
which branch is checked out**. A "150-attempted" checkpoint is fully and permanently
reconstructible from *any later* (larger) `outputs/` — including after Stage 1/2 has moved on
to 628 stories — by filtering to just the first 150 ids of the master ordered list. So there's
nothing to "freeze in time"; just remember which id-slice a checkpoint used (a few-KB text
file, not a copy of the data itself).

All commands below run from `Evaluation/Phase 2/ambiguity_detection/`, with the **`Evaluation`
branch checked out** (single consolidated tree — see Stage 0.4 above for why the master id
list needs its own synced copy here, since `pre_preparation/` itself is only tracked on
`KG_Gen` and isn't present while `Evaluation` is checked out).

### 3.1 — Slice the story-id list for this checkpoint
```bash
python make_scale_ids.py --tag 200 --limit 200
```
- Takes the first `--limit` ids from `Evaluation`'s own committed copy of the master list
  (`Evaluation/Phase 1/Labelling Setup/story_ids_batch_combined_no.txt` — **make sure it's
  synced per Stage 0.4 first**; override with `--master` to point elsewhere) and writes them to
  `scale_ids/<tag>.txt` — plain text, one id per line, tiny, **committed** (this — not a data
  copy — is the thing worth keeping for reproducibility).
- `--tag` = the **attempted** count (matches the existing `syn100`/`syn150` convention).
- Sanity-checks against `outputs/` (untracked, present regardless of branch) by default
  (`--outputs-dir` / `CG_OUTPUTS_DIR` to point elsewhere) and prints how many of those ids are
  already extracted / working / how many relations — confirm this looks right (roughly
  monotonic vs. the last checkpoint) before continuing. It's fine if Stage 1/2 hasn't reached
  every id in the slice yet (the next step just skips missing files) or has already moved past
  `--limit` (irrelevant — only the first N ids are used, regardless of how much further
  `outputs/` has grown).

### 3.2 — Build synthetic + real training data for this scale
```bash
TAG=200
IDS="$(pwd)/scale_ids/$TAG.txt"
CG_STORY_IDS_FILE="$IDS" CG_OUT_PREFIX="syn${TAG}_"  CG_OUT_SUBDIR="data_scaling" python convert_data.py
CG_STORY_IDS_FILE="$IDS" CG_OUT_PREFIX="real${TAG}_" CG_OUT_SUBDIR="data_scaling" python build_abg_train.py
```
- `convert_data.py` (synthetic V1: jitter + hard-negative) and `build_abg_train.py` (real,
  human-marked, both classes, no quality filter — see `DATA_WALKTHROUGH.md`) both read
  `outputs/` directly (untracked, present regardless of branch — no `CG_OUTPUTS_DIR` override
  needed in the normal single-tree setup), filtered to `CG_STORY_IDS_FILE`'s ids, and write
  scale-tagged filenames into `data_scaling/` instead of the plain `data/train.jsonl` etc. (so
  this **never** touches the canonical non-scaled data used by Exp 1–7). `build_abg_train.py`'s
  leakage guard checks against the **v2 test** (`data/test_v2_abgtest.jsonl`,
  0-overlap-by-construction against the whole 628-story pool) — it will fail loudly if
  something is wrong; do not bypass it.
- Real is trained on **the same working stories as synthetic at this scale** — automatic, since
  `training_story_ids()` (imported from `build_abg_test.py`) applies the same id filter.
- `test.jsonl` is **not** rebuilt — it's scale-independent (leakage-free against the whole
  628-story pool by construction) and already lives in `data_scaling/test.jsonl`, kept in sync
  with `data/test_v2_abgtest.jsonl`.
- Sanity-check the printed example/story counts against 3.1's numbers before uploading.

### 3.3 — Push the updated dataset to Kaggle
```bash
export KAGGLE_API_TOKEN=$(python3 -c "import json; print(json.load(open(r'C:\Users\Subham Anand\.kaggle\kaggle.json'))['key'])")
kaggle datasets version -p "Evaluation/Phase 2/ambiguity_detection/data_scaling" -m "add scale $TAG" -r zip
```
- Run from the `ClarifiGraph` repo root (`Evaluation` checked out). `kaggle datasets version` **replaces the whole dataset**
  with the contents of `-p`'s directory — `data_scaling/` must therefore contain **every** prior
  scale's files too (`syn100_*`, `syn150_*`, `real100_*`, `real150_*`, `test.jsonl`), not just
  the new `syn200_`/`real200_` ones, or the older scales silently vanish from Kaggle. 3.2 only
  *adds* new files to the existing `data_scaling/` dir, so this is automatic as long as
  `data_scaling/` itself is never wiped between runs (it's committed to git for exactly this
  reason — see 3.6).
- Wait ~60s after pushing for Kaggle to finish processing before pushing the kernel.

### 3.4 — Push the training kernel
```bash
kaggle kernels push -p "Evaluation/Phase 2/ambiguity_detection/kaggle"
```
- **No notebook edit needed for a new scale.** The data-loading cell auto-discovers every
  `{tag}_train.jsonl`/`{tag}_val.jsonl` pair present in the Kaggle dataset (globs `DATA_DIR`),
  and the config-grid cell iterates over whatever tags were discovered — so `syn200`/`real200`
  join the 8-config grid (→ 12 configs × 5 seeds = 60 runs) automatically once 3.3 lands.
  `SEEDS = [42, 43, 44, 45, 46]` (5 seeds) is the current default — only change it if the user
  asks for a different seed count.
- If the run needs to change *which* configs train (e.g. drop an old scale to save time), that's
  the one thing that still needs a manual edit — see cell `configs` / the `sources` dict in the
  notebook.

### 3.5 — Poll + fetch
```bash
kaggle kernels status gabbar365/clarifigraph-ambiguity-detection-modernbert
# … once COMPLETE:
kaggle kernels output gabbar365/clarifigraph-ambiguity-detection-modernbert -p <scratchpad-dir>
```
- Runtime scales roughly linearly with **(configs × seeds)**: the 8-config × 5-seed (40-run) Exp
  10 took ~1h40m ⇒ ~2.5 min/run. A new scale **adds** 2 configs (synN_full, synN_qonly —
  `realN` is optional, only add it if you also want the real-vs-synthetic comparison at this
  scale) × 5 seeds ⇒ budget accordingly (e.g. adding scale 200 alone ≈ +25 min; adding
  `real200` too ≈ +50 min on top of the existing grid).
- Use a background `Monitor` poll loop for the wait (see prior sessions), but always **re-check
  status directly** before concluding — a monitor task can die silently without notifying.

### 3.6 — Record the result (do both, every time)
1. **`RESULTS_EXP.md`** — append a new numbered experiment section (goal, setup, PR-AUC table,
   positive-class @ tuned-threshold table, per-seed `<details>` block, inference, what more) in
   the same format as Exp 8–10. Refresh the "At a glance" table + "Cross-experiment synthesis."
   (Standing instruction — see `[[results-exp-ledger-upkeep]]` memory.)
2. **`SCALING_CURVE.md`** — append one row per `(scale, source, input)` to the cumulative table
   (the "100 then 150 then 200…" stacked record) — this is what a scaling-curve plot reads from;
   `RESULTS_EXP.md` stays the narrative/noise history, `SCALING_CURVE.md` stays the plottable
   summary.
3. Copy the fetched `results.json`/`results.md` into `results_exp/result_exp_<N>.json` /
   `result_exp_<N>.md`, where `N` is this run's number in `RESULTS_EXP.md` — **one shared
   folder**, files named by experiment number, not a new folder per run (all prior experiments'
   raw results already live here this way — see `RESULTS_EXP.md`'s Provenance section).
4. Commit + push: `scale_ids/<tag>.txt` (tiny, the actual reproducibility artifact),
   `data_scaling/*.jsonl` (the small derived training data), and `results_exp/result_exp_<N>.*`
   — all on the `Evaluation` branch. Update `worklog-temp/session-03.md`.

### Notes / gotchas
- `data_scaling/` is intentionally **separate** from `data/` — `data/` holds the original
  non-scaled Exp 1–7 files (`train.jsonl`, `real_train.jsonl`, …) plus the canonical
  `test_v2_abgtest.jsonl`; scale runs never touch it.
- The **v1** test (`build_abg_test.py`, `data/abg_test_manifest.json`, 28 stories) is superseded
  by **v2** (`build_abg_test_v2.py`, `data/test_v2_abgtest.jsonl`, 82 stories,
  leakage-free-by-construction against the whole 628-pool) — v1's leakage guarantee was only
  against the ~79-story pool it was built against, so it silently starts overlapping once
  training scales past that. Don't resurrect v1's manifest as the leakage-guard source.
- A scale checkpoint is reconstructible **forever**, from any later `outputs/` — just re-run
  `make_scale_ids.py --tag <N> --limit <N>` (or reuse the already-committed `scale_ids/<N>.txt`)
  and re-run 3.2. Nothing needs to be preserved except the id-slice file itself.

---

## Notes
- Story ids are strings; the source of story text is `coqa_abg_ambiguous_stories.json` (628 stories).
- Per-batch id lists live on `KG_Gen` under `pre_preparation/` (`combine_batch.py` produces
  `story_ids_batch_combined_no_current_<N>.txt`; MAIN is `story_ids_batch_combined_no.txt`).
- Rotate the OpenRouter key / Neo4j password if the old notebook's committed keys were ever live.
