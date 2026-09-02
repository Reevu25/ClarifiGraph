# Question-only dedup silently overwrites labels — quantified, not yet fixed

**Status:** confirmed methodological issue, fully quantified below — **not yet remediated**. Flagged
during the volume-matching experiment's setup (2026-08-21); parked for now on explicit instruction
to continue with the planned experiment first and fix this separately (see "Decision for now" below).

## Summary

Every question-only view in this project — train, val, **and the shared 203-example test set** — is
built by `dedupe_target_only()`, which collapses rows sharing identical `target_only_text` (story +
bare target question, prior-turn history stripped) into one, keeping `label = max(...)` of the
colliding rows. This is silently **overwriting ground-truth labels**, not just removing duplicates,
and it affects **real** data far more than **synthetic**: at every scale, ~16% of real's raw training
rows (~22–25% of the resulting deduped training set) belong to a collision group where the *same*
bare question text appeared with *both* labels 0 and 1 across different dialogue positions — and the
max-rule forces the collapsed example to 1 regardless. Synthetic shows **0.0% at every one of the 7
scales**. The identical mechanism does the same thing to the shared test set (12.8% of raw / 17.1%
of the deduped 152-example test set), which means **every question-only PR-AUC/recall/F1 number
published in this project (Exp 8 through Exp 14) was evaluated against a test set smaller and more
positive-skewed than the "203 examples, base rate 0.384" documented everywhere it was reported.**

## The mechanism, grounded in code

`build_example()` (`build_abg_test.py`, imported by `build_abg_train.py`) turns each
`coqa_abg_train.json` entry into **one row**, computing both fields at once:

```python
"input_text": serialize(story_text, turns),                     # full history + target turn
"target_only_text": f"{CTX} {story_text}\n{USR} {target_q}",     # story + bare question, NO history
```

`dedupe_target_only()` (defined inline in every training notebook) then does this, for train, val,
**and test alike**, whenever the question-only view is built:

```python
def dedupe_target_only(rows):
    seen = {}
    for r in rows:
        key = r["target_only_text"]
        if key in seen:
            seen[key]["label"] = max(seen[key]["label"], r["label"])   # <- silent label overwrite
        else:
            seen[key] = {"target_only_text": key, "label": r["label"]}
    return list(seen.values())
```

Two *different* dialogue turns collide under this key whenever their bare question text is
literally identical once prior-turn context is stripped — e.g. "What did he say?" or "Where did
they go?" recurring at different points in the same story. This is common in real Abg-CoQA/CoQA
data (short, coreference-heavy questions by design) and rare in synthetic data (longer,
relation-specific, LLM-generated questions).

**The dedup function has two different, unlabeled meanings depending on why a collision
happened**, and the code cannot tell them apart:
1. **True duplicate** — the same underlying example emitted more than once (this is what the
   mechanism was evidently built for). Collapsing is harmless.
2. **Coincidental text collision** — two genuinely different turns, different true labels, that
   happen to reduce to the same bare-text string. Collapsing here **destroys information and
   manufactures a positive label** the bare text alone does not support for one of the two
   original instances.

Synthetic collisions are ~100% type (1). Real collisions are, per the numbers below, roughly
40–45% type (2) — a large and *consistent* fraction, not noise.

## Quantification — how big is this, relative to the total

### Real, training data — every scale

| Scale | Raw rows | Deduped rows | Multi-row groups | **Label-flip-risk groups** | Flip-risk as % of raw | Flip-risk as % of deduped | Pos. rate before | Pos. rate after |
|---|---|---|---|---|---|---|---|---|
| 100 | 201 | 138 | 63 | **31** | 15.4% | 22.5% | 39.3% | 53.6% |
| 150 | 327 | 226 | 96 | **51** | 15.6% | 22.6% | 38.8% | 53.1% |
| 200 | 424 | 297 | 124 | **70** | 16.5% | 23.6% | 40.6% | 54.5% |
| 250 | 526 | 370 | 154 | **91** | 17.3% | 24.6% | 40.9% | 55.4% |
| 300 | 631 | 442 | 188 | **105** | 16.6% | 23.8% | 41.2% | 55.9% |
| 350 | 738 | 519 | 215 | **116** | 15.7% | 22.4% | 41.5% | 55.5% |
| 400 | 817 | 575 | 238 | **128** | 15.7% | 22.3% | 41.2% | 54.8% |
| **Σ (7 scales)** | **3664** | **2567** | **1078** | **592** | **16.2%** | **23.1%** | — | — |

"Label-flip-risk groups" = groups where the collision genuinely mixed a 0 and a 1 (not just two
identically-labeled rows merging harmlessly). Every real deduped training set, at every scale, has
**roughly a quarter of its examples sitting in a group whose label was forced to 1 by the max-rule**,
consistently — 22.3% to 24.6% across all 7 scales, not concentrated at one scale. Real's question-only
positive rate is inflated from ~41% (its own full-context rate) to ~55% by this mechanism alone, at
every scale.

### Real, validation data — every scale

| Scale | Raw rows | Deduped rows | Label-flip-risk groups | Flip-risk as % of raw |
|---|---|---|---|---|
| 100 | 23 | 15 | 2 | 8.7% |
| 150 | 37 | 28 | 6 | 16.2% |
| 200 | 48 | 39 | 6 | 12.5% |
| 250 | 64 | 45 | 8 | 12.5% |
| 300 | 75 | 54 | 11 | 14.7% |
| 350 | 75 | 53 | 12 | 16.0% |
| 400 | 81 | 59 | 13 | 16.0% |

Same pattern, smaller absolute counts (val is ~10% of train by design). This also means
**checkpoint selection and threshold tuning** for every real-question-only run have been done
against a val set with the same label-collapse artifact.

### Synthetic, training data — every scale, for contrast

| Scale | Raw rows | Deduped rows | Multi-row groups | Label-flip-risk groups | Pos. rate before | Pos. rate after |
|---|---|---|---|---|---|---|
| 100 | 521 | 511 | 9 | **0** | 38.0% | 38.7% |
| 150 | 801 | 789 | 11 | **0** | 39.1% | 39.7% |
| 200 | 1009 | 996 | 12 | **0** | 39.5% | 40.1% |
| 250 | 1318 | 1300 | 16 | **0** | 38.8% | 39.4% |
| 300 | 1533 | 1516 | 16 | **0** | 39.5% | 39.9% |
| 350 | 1799 | 1773 | 22 | **0** | 38.9% | 39.4% |
| 400 | 1938 | 1915 | 20 | **0** | 38.8% | 39.2% |

**Zero mixed-label collisions at every single scale.** Synthetic's small handful of collapsed rows
(9–22 per scale) are all true duplicates; the mechanism does exactly what it was presumably built
to do, for this source. The asymmetry with real is total, not partial.

### The shared 203-example test set — used identically in every experiment (Exp 8–14)

| | Full-context (as documented everywhere) | Question-only (what was actually evaluated) |
|---|---|---|
| Examples | 203 | **152** |
| Positive rate | 38.4% | **49.3%** |
| Label-flip-risk groups | — | **26** (17.1% of the 152) |

Every markdown table in `RESULTS_EXP.md` / `SCALING_CURVE.md` prints "Baselines: majority 0.384" on
the same row as a question-only PR-AUC number — but the majority baseline for the 152-example set the
question-only model was *actually* scored against would be **~0.493**, not 0.384. The stated 0.470
position-probe baseline has the same problem. This does not necessarily change which config "won" a
given comparison (question-only vs question-only comparisons still evaluate on the same 152-example
set as each other), but it means:
- **Every absolute question-only number's "beats the baseline by X" framing has been using the
  wrong baseline.**
- Real's near-ceiling question-only recall (0.983 at scale 400, the ledger's most cited over-firing
  statistic) was measured against a test set whose own positive rate is 49.3%, not 38.4% — a less
  extreme base rate to be "over-firing" relative to than every writeup implies.

## Implications for the existing ledger

- **Relative comparisons within a fixed input mode likely survive**, because every question-only
  config compares against the *same* 152-example deduped test — the "synthetic wins macro-F1 at all
  7 scales" / "real wins recall at all 7 scales" *rankings* are probably still valid, since both sides
  of each comparison share the identical (relabeled) ground truth.
- **Absolute numbers and baseline-relative framing need re-reading.** Every "PR-AUC of 0.52 vs base
  rate 0.38" statement for a question-only config was, in the base-rate sense, actually being
  compared to the wrong number.
- **Full-context vs question-only comparisons are comparing different populations**, not just
  different views of the same 203 examples — 203 vs 152, at different positive rates. The
  long-standing "question-only ≫ full-context" finding has never been a clean apples-to-apples
  comparison in this respect.
- **Training-side**: real's inflated positive rate (~55% vs its own true ~41%) at every scale is a
  plausible *contributing* explanation for real's characteristic near-ceiling recall / worst macro-F1
  — the training labels themselves are pushed toward "ambiguous" before the model ever trains,
  independent of the volume question this project is currently investigating.

None of this is presented as fully explaining any prior finding — it is a genuine confound that has
not been isolated from "real over-fires because of something intrinsic to real data" vs "real
over-fires partly because 22–25% of its training labels were forced positive by a merge rule."

## Decision for now

Per explicit instruction: **continue with the volume-matching experiment as designed**, using this
same dedup treatment (consistent with every prior experiment, so the new `synMATCHED` rows stay
comparable to `syn`/`real` in the master table) — and fix this separately afterward rather than
block the current experiment on it. The volume-matching experiment's internal validity is not
compromised by this issue specifically, since all three rows being compared (`syn`, `real`,
`synMATCHED`) share the identical test-set treatment; what changes is how the *absolute* numbers
across the whole ledger should be read once this is fixed.

## Remediation options (not yet chosen)

1. **Only merge groups where all labels agree; keep disagreeing groups as separate rows.** Preserves
   all information, no manufactured labels — but reintroduces literal train-time duplicate text with
   contradictory labels for those rows, which a classifier cannot resolve from the bare text alone
   (arguably an honest reflection of the real ambiguity, not a bug).
2. **Drop mixed-label groups entirely** from train/val/test. Cleanest — no synthetic labels — but
   shrinks real's already-small examples further (drops ~22–25% of an already-small training set;
   ~17% of the 152-example question-only test).
3. **Majority vote instead of max**, tie-broken conservatively. Reduces but does not eliminate the
   systematic upward bias (most collision groups here are size 2, so most cases are ties anyway).
4. **Skip dedup for real entirely**, since real's collisions are structurally different from
   synthetic's (see mechanism section) — but then identical-text rows with different labels sit in
   train as-is, contradictory signal without any resolution.

## What to check once this is fixed

- Re-run the affected question-only baselines/comparisons on a corrected test set and see whether
  "question-only ≫ full-context" and "real over-fires" survive at their previously reported
  magnitude.
- Whether synthetic's near-zero collision rate is itself worth stating as evidence that synthetic
  data does not suffer from the same short-question/coreference-collision structure as real
  CoQA-derived data — a difference in *data character*, not just volume or quality.
