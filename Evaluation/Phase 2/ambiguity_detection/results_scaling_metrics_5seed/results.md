# Ambiguity Detection â€” Scaling on the NEW test (K=5 seeds)

Synthetic **V1** (jitter+hard-negative) and **real** Abg-CoQA, at the **100-attempted (79 work)** vs **150-attempted (127 work)** scales, on the **new leakage-free** test (`coqa_abg_test`, 0 pool overlap). Real trained on the same working stories as synthetic at each scale.

`answerdotai/ModernBERT-base` | max_length=1024 | seeds=[42, 43, 44, 45, 46] | class-weighted CE | sdpa | fp16 | best ckpt by val PR-AUC

**PR-AUC (mean Â± std over 5 seeds)** â€” base rate / random = **0.38**:

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| **Synthetic â€” 100 (79 work)** | 0.440 Â± 0.051 | 0.508 Â± 0.031 |
| **Synthetic â€” 150 (127 work)** | 0.399 Â± 0.029 | 0.530 Â± 0.031 |
| **Real â€” 100 (79 work)** | 0.426 Â± 0.030 | 0.508 Â± 0.048 |
| **Real â€” 150 (127 work)** | 0.443 Â± 0.040 | 0.522 Â± 0.017 |

Baselines (single-shot): majority 0.384 Â· position-probe 0.470

**Positive-class metrics @ val-tuned threshold (mean Â± std)** â€” for Abg-CoQA paper comparison:

| Config | Precision | Recall | F1 | macro-F1 |
|---|---|---|---|---|
| `syn100_full_context` | 0.448 Â± 0.077 | 0.538 Â± 0.263 | 0.446 Â± 0.079 | 0.490 Â± 0.065 |
| `syn100_question_only` | 0.484 Â± 0.009 | 0.864 Â± 0.033 | 0.620 Â± 0.014 | 0.391 Â± 0.021 |
| `syn150_full_context` | 0.384 Â± 0.008 | 0.818 Â± 0.095 | 0.520 Â± 0.018 | 0.390 Â± 0.054 |
| `syn150_question_only` | 0.494 Â± 0.009 | 0.848 Â± 0.079 | 0.623 Â± 0.022 | 0.422 Â± 0.053 |
| `real100_full_context` | 0.408 Â± 0.042 | 0.600 Â± 0.175 | 0.475 Â± 0.062 | 0.493 Â± 0.050 |
| `real100_question_only` | 0.491 Â± 0.007 | 0.904 Â± 0.068 | 0.636 Â± 0.021 | 0.389 Â± 0.033 |
| `real150_full_context` | 0.393 Â± 0.015 | 0.838 Â± 0.112 | 0.533 Â± 0.026 | 0.401 Â± 0.077 |
| `real150_question_only` | 0.493 Â± 0.003 | 0.973 Â± 0.024 | 0.654 Â± 0.007 | 0.348 Â± 0.020 |

Per-seed test PR-AUC:
- `syn100_full_context`: [0.394, 0.476, 0.497, 0.47, 0.365]
- `syn100_question_only`: [0.48, 0.491, 0.503, 0.5, 0.568]
- `syn150_full_context`: [0.378, 0.391, 0.364, 0.444, 0.419]
- `syn150_question_only`: [0.511, 0.587, 0.497, 0.523, 0.532]
- `real100_full_context`: [0.383, 0.434, 0.401, 0.462, 0.452]
- `real100_question_only`: [0.502, 0.482, 0.447, 0.591, 0.516]
- `real150_full_context`: [0.497, 0.446, 0.394, 0.476, 0.403]
- `real150_question_only`: [0.542, 0.5, 0.504, 0.539, 0.524]

Read the Â± bands: non-overlapping => real gap; overlapping => GPU/seed noise. The new test (203 ex / 78 pos) tightens bands vs the old (72 / 21). Lead with threshold-free PR-AUC.