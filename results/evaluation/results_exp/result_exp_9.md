# Ambiguity Detection â€” Scaling on the NEW test (K=3 seeds)

Synthetic **V1** (jitter+hard-negative) and **real** Abg-CoQA, at the **100-attempted (79 work)** vs **150-attempted (127 work)** scales, on the **new leakage-free** test (`coqa_abg_test`, 0 pool overlap). Real trained on the same working stories as synthetic at each scale.

`answerdotai/ModernBERT-base` | max_length=1024 | seeds=[42, 43, 44] | class-weighted CE | sdpa | fp16 | best ckpt by val PR-AUC

**PR-AUC (mean Â± std over 3 seeds)** â€” base rate / random = **0.38**:

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| **Synthetic â€” 100 (79 work)** | 0.401 Â± 0.009 | 0.520 Â± 0.044 |
| **Synthetic â€” 150 (127 work)** | 0.419 Â± 0.042 | 0.527 Â± 0.015 |
| **Real â€” 100 (79 work)** | 0.393 Â± 0.030 | 0.531 Â± 0.029 |
| **Real â€” 150 (127 work)** | 0.437 Â± 0.044 | 0.513 Â± 0.012 |

Baselines (single-shot): majority 0.384 Â· position-probe 0.470

**Positive-class metrics @ val-tuned threshold (mean Â± std)** â€” for Abg-CoQA paper comparison:

| Config | Precision | Recall | F1 | macro-F1 |
|---|---|---|---|---|
| `syn100_full_context` | 0.403 Â± 0.015 | 0.769 Â± 0.093 | 0.526 Â± 0.012 | 0.454 Â± 0.053 |
| `syn100_question_only` | 0.488 Â± 0.015 | 0.853 Â± 0.066 | 0.620 Â± 0.030 | 0.412 Â± 0.013 |
| `syn150_full_context` | 0.401 Â± 0.024 | 0.803 Â± 0.079 | 0.532 Â± 0.002 | 0.432 Â± 0.074 |
| `syn150_question_only` | 0.499 Â± 0.008 | 0.822 Â± 0.072 | 0.620 Â± 0.021 | 0.448 Â± 0.036 |
| `real100_full_context` | 0.364 Â± 0.018 | 0.769 Â± 0.137 | 0.492 Â± 0.040 | 0.364 Â± 0.054 |
| `real100_question_only` | 0.497 Â± 0.005 | 0.938 Â± 0.088 | 0.648 Â± 0.018 | 0.376 Â± 0.065 |
| `real150_full_context` | 0.370 Â± 0.015 | 0.825 Â± 0.111 | 0.510 Â± 0.035 | 0.353 Â± 0.031 |
| `real150_question_only` | 0.486 Â± 0.001 | 0.902 Â± 0.049 | 0.631 Â± 0.013 | 0.372 Â± 0.030 |

Per-seed test PR-AUC:
- `syn100_full_context`: [0.408, 0.406, 0.388]
- `syn100_question_only`: [0.458, 0.553, 0.55]
- `syn150_full_context`: [0.36, 0.443, 0.455]
- `syn150_question_only`: [0.547, 0.52, 0.512]
- `real100_full_context`: [0.379, 0.364, 0.434]
- `real100_question_only`: [0.548, 0.49, 0.554]
- `real150_full_context`: [0.389, 0.496, 0.425]
- `real150_question_only`: [0.498, 0.514, 0.527]

Read the Â± bands: non-overlapping => real gap; overlapping => GPU/seed noise. The new test (203 ex / 78 pos) tightens bands vs the old (72 / 21). Lead with threshold-free PR-AUC.