# Ambiguity Detection — Multi-seed Results (2×2)

We fine-tuned **ModernBERT** to flag each user turn as *ambiguous* / *not ambiguous*, tested on
the **same real, human-labeled Abg-CoQA** set (72 turns, unseen stories). We ran a **2×2** —
two training sources (**our synthetic data** vs **real Abg-CoQA**) × two inputs (**full
conversation** vs **question-only**) — and, because single runs are noisy, trained **each config
over 3 seeds** and report **mean ± std**.

**PR-AUC** = how well the model *ranks* ambiguous turns above non-ambiguous (higher = better;
**0.29 = random** here). We lead with it because the models over-predict "ambiguous" at a raw
0.5 cutoff, which distorts accuracy/F1.

### PR-AUC — mean ± std over 3 seeds (random = 0.29)

| Trained on ↓ / Input → | Full conversation | Question-only |
|---|---|---|
| **Our synthetic data** | 0.37 ± 0.03 | **0.54 ± 0.07** |
| **Real Abg-CoQA** | 0.34 ± 0.06 | 0.46 ± 0.08 |

Baselines: majority 0.29 · "cheat-check" position probe 0.34.

**Takeaways (read the ± bands — overlapping = within noise):**
- **Our synthetic training matches (slightly beats) real Abg-CoQA training.** In every cell the
  synthetic mean is ≥ the real mean; the bands overlap, so honestly it's *"at least a tie,
  trending synthetic-better."* Training on our scalable generated data is **not worse** than
  training on the real human dataset — the goal we set out to test.
- **Dialogue history doesn't help — it hurts.** Question-only beats full-conversation in both
  regimes (synthetic bands don't even overlap: 0.54 vs 0.37). The current turn carries the signal.
- **Multi-seed mattered.** A single earlier run had said "real beats synthetic" — that was
  **noise**: retraining the same config swings PR-AUC ±0.03–0.08 (GPU non-determinism on 72 test
  turns). Averaging over seeds flipped that false conclusion.
- **Caveat.** Bands are still wide (72 test turns). "Synthetic > real" is a *trend*, not proven;
  a bigger real test + more seeds would tighten it.
