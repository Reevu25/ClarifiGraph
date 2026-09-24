# Ambiguity Detection â€” Scaling on the NEW test (K=3 seeds)

Synthetic **V1** (jitter+hard-negative, the winning recipe) and **real** Abg-CoQA, at the **100-attempted (79 working)** vs **150-attempted (127 working)** story scales, all on the **new leakage-free** test (`coqa_abg_test`, 0 overlap with the training pool). Real is trained on the same working stories as synthetic at each scale.

`answerdotai/ModernBERT-base` | max_length=1024 | seeds=[42, 43, 44] | class-weighted CE | sdpa | fp16 | best ckpt by val PR-AUC

**PR-AUC (mean Â± std over 3 seeds)** â€” base rate / random = **0.38**:

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| **Synthetic â€” 100 (79 work)** | 0.386 Â± 0.036 | 0.492 Â± 0.020 |
| **Synthetic â€” 150 (127 work)** | 0.410 Â± 0.046 | 0.562 Â± 0.006 |
| **Real â€” 100 (79 work)** | 0.403 Â± 0.021 | 0.502 Â± 0.003 |
| **Real â€” 150 (127 work)** | 0.447 Â± 0.014 | 0.521 Â± 0.027 |

Baselines (single-shot): majority 0.384 Â· position-probe 0.470

Per-seed test PR-AUC:
- `syn100_full_context`: [0.421, 0.401, 0.336]
- `syn100_question_only`: [0.518, 0.471, 0.488]
- `syn150_full_context`: [0.418, 0.462, 0.35]
- `syn150_question_only`: [0.556, 0.561, 0.57]
- `real100_full_context`: [0.378, 0.404, 0.428]
- `real100_question_only`: [0.506, 0.5, 0.5]
- `real150_full_context`: [0.467, 0.44, 0.435]
- `real150_question_only`: [0.556, 0.516, 0.49]

Read the Â± bands: non-overlapping => the gap is real; overlapping => within GPU/seed noise. Lead with threshold-free PR-AUC. Compare this (new test) to the old-test scoreboard.