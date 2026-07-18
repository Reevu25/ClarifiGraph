# Ambiguity Detection — Real-Data Results (2×2)

We fine-tuned **ModernBERT** to flag each user turn as *ambiguous* / *not ambiguous*, and tested
everything on the **same real, human-labeled Abg-CoQA** set (72 turns, unseen stories). We ran a
**2×2**: two training sources (**our synthetic data** vs **real Abg-CoQA**) × two inputs
(**full conversation** vs **question-only**, i.e. with vs without dialogue history).

**PR-AUC** = how well the model *ranks* ambiguous turns above non-ambiguous ones, independent of
any cutoff (higher = better; **0.29 = random** on this set). We lead with it because the models
over-predict "ambiguous" at a raw 0.5 cutoff, which distorts accuracy/F1.

### PR-AUC scoreboard (real test, random = 0.29)

| Trained on ↓ / Input → | Full conversation | Question-only |
|---|---|---|
| **Our synthetic data** | 0.32 | 0.44 |
| **Real Abg-CoQA** | 0.38 | **0.58** |

Baselines: majority 0.29 · "cheat-check" position probe 0.34.

**Takeaways:**
- **Dialogue history doesn't help — it hurts.** Question-only beats full-conversation in *both*
  training regimes (0.44 vs 0.32; 0.58 vs 0.38). Even the *real*-trained model does better without
  history. The current turn carries the signal; the prior turns add noise. This is our most
  consistent finding (holds across runs and training sources).
- **Real training beats synthetic (as expected), and synthetic gets partway.** For the best
  (question-only) setup, synthetic training reaches 0.44 vs real's 0.58 — about **half** the lift
  above random. So our scalable synthetic data teaches something real, but there's a real
  data-quality gap to close, not a "matches real" claim.
- **Synthetic still beats the baselines**, so the generated data is genuinely useful, not just
  echoing our own pipeline.
- **Caveat — numbers are noisy.** Only 72 test turns; retraining the *same* model shifts PR-AUC by
  ~0.05–0.10 (GPU non-determinism). Trust the **patterns** (question-only > full; real ≥ synthetic),
  not the exact decimals. Next: bigger real test + averaging over seeds.
