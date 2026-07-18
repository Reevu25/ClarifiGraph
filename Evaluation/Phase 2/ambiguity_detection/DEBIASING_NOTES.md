# Remove the assumption of independent prior turns for the examples

**Status:** design note / intended next step — **not yet implemented**. Current pipeline
(`convert_data.py`) uses prior-turn *depth jitter*, which this note argues to replace.

## The problem with what we do now

The current de-confounding (jitter) **drops prior turns** to vary the ambiguous turn's depth so
turn-count stops predicting the label. That silently assumes **prior turns are independent,
droppable filler** with no role in the ambiguous turn's meaning. That assumption is wrong — prior
turns are genuine context, and throwing them away is likely part of why the full-context model
transferred *worse* than question-only (its "context" during training was jittered/degraded).

## Why "keep all priors + hard-negative reply" does **not** fix it (the crux)

Suppose we keep **all** K prior turns for every example (full context). Then, with a K=2 example:

| turn (target) | depth (#ASST before it) | label |
|---|---|---|
| prior Q1 | 0 | 0 |
| prior Q2 | 1 | 0 |
| **ambiguous** | **2** | **1** |
| reply (hard-neg) | 3 | 0 |

The ambiguous turn is now **pinned at depth 2** (it always follows exactly K priors), and the
reply-negative sits at depth **3** — a *different* depth. So **depth still perfectly separates
the classes** (`depth == 2 ⟺ ambiguous`). The hard-negative reply doesn't help here **because it
never lands at the same depth as a positive.** Keeping all priors re-creates the very shortcut
jitter was removing.

## The theoretical root (why no clever trick escapes it)

To un-learn a spurious feature, a model needs **counterexamples where the feature and the label
diverge** — here, a **not-ambiguous turn at depth 2** (the positives' depth). This is not a
limitation of one method; it's fundamental:

- Debiasing (PoE / reweighting) only **redirects** learning toward examples the shortcut gets
  wrong. *"Without counterexamples in the training distribution that break these shortcuts, the
  main model cannot learn to distinguish genuine reasoning from exploitable biases"* — Wu et al.,
  ACL 2022.
- Networks **do** learn the real features **"as long as the spurious correlation is not
  perfect"**; debiasing algorithms "can fail completely" under perfect correlation — *Complexity
  Matters*, 2024.
- Feature-removal methods (adversarial gradient-reversal; INLP null-space projection, Ravfogel
  et al. 2020) strip the feature from the representation, but when the feature ≈ the label they
  also strip label signal — so they, too, need some divergence to prefer content over shortcut.

So: **the fix must create depth-overlap between the classes** (both labels present at the same
depth). Jitter does that by *shrinking positives' context* (bad). The alternative is to do it by
*adding negatives at the positives' depth* — without touching the positives' context.

## The way out (proposed)

**Keep every prior turn for every ambiguous example, and break position with genuine
matched-depth counterexamples instead of jitter:**

1. **Full context for positives.** Drop the depth jitter entirely. Every ambiguous example keeps
   all K prior turns (real context; no independence assumption).
2. **Matched-depth negatives.** Add **non-ambiguous turns that sit at depth K (and every other
   depth)**, drawn from **unambiguous multi-turn dialogues** (the unambiguous-dialogue data we
   already have; keep story-disjoint from the real test to avoid leakage). Now depth 2 contains
   *both* classes — the correlation is broken by real counterexamples, not by mutilating the
   positive. This is the cheap, principled version of "generate counterexamples" (Wu et al.).
3. **(Optional booster) model-level debiasing**, now that counterexamples exist:
   - **Group DRO** with groups = (depth × label) — optimize the worst group;
   - or **Product-of-Experts** with the existing turn-count position-probe as the frozen bias model;
   - or **INLP** null-space projection of depth from the `[CLS]` representation.
   Per *Complexity Matters*, once the correlation is merely *imperfect*, plain training may already
   learn the content feature — so treat (3) as an enhancement, not a prerequisite.
4. **(Orthogonal) look-ahead augmentation.** Optionally include the *next* turn as context on some
   examples — adds realism/variety, but note it does **not** by itself break position.

### Why this is better than jitter
- Positives keep their **full, real context** (the whole point).
- Counterexamples are **real unambiguous turns**, so they also improve realism / transfer.
- Position is de-correlated by **data overlap**, the only thing that provably works, rather than by
  discarding signal.

## Open questions / to validate
- **Imbalance:** matched-depth negatives add negatives → handle with class weights (already in the
  loss). Measure the new positive rate.
- **How many** matched-depth negatives per depth to fully flatten depth→label (aim: position-probe
  at the majority floor on *train/val*, not just real test).
- **Source of negatives:** synthetic unambiguous dialogues (keeps the "pure-synthetic training"
  story) vs. held-out real unambiguous turns (stronger, but mixes real data into training).
- **Does (3) add value** over just (1)+(2) at our scale? A/B it.

## Verification (when implemented)
Re-run the Kaggle notebook and compare against the current jitter baseline:
- real-test PR-AUC (full-context should improve if context now helps);
- the **position-only probe** should sit at the floor on **train/val** too (not only real test);
- confirm the full-context vs question-only gap — the hypothesis is that with real context
  preserved, full-context should finally match or beat question-only.

## References
- Wu et al., *Generating Data to Mitigate Spurious Correlations in NLI*, ACL 2022 —
  https://aclanthology.org/2022.acl-long.190.pdf
- Qiu et al., *Complexity Matters: Dynamics of Feature Learning in the Presence of Spurious
  Correlations*, 2024 — https://arxiv.org/html/2403.03375v3
- Ravfogel et al., *Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection
  (INLP)*, ACL 2020 — https://aclanthology.org/2020.acl-main.647/
- Sagawa et al., *Distributionally Robust Optimization (Group DRO)* — worst-group training.
- Debiasing families: *Bias Experts* (2023) https://arxiv.org/pdf/2312.03577 ; *Debiasing Masks*
  (2022) https://arxiv.org/pdf/2210.16079
