# Ambiguity Detection -- Scale 200 only (K=5 seeds)

Synthetic **V1** (jitter+hard-negative) and **real** Abg-CoQA, trained ONLY on the **200-attempted** scale, on the **new leakage-free** test (`coqa_abg_test`, 0 pool overlap). Real trained on the same working stories as synthetic at this scale. Cross-scale comparison (vs 100/150) lives in `SCALING_CURVE.md`, not here.

`answerdotai/ModernBERT-base` | max_length=1024 | seeds=[42, 43, 44, 45, 46] | class-weighted CE | sdpa | fp16 | best ckpt by val PR-AUC

**PR-AUC (mean +/- std over 5 seeds)** -- base rate / random = **0.38**:

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| **Synthetic -- 200** | 0.403 +/- 0.015 | 0.509 +/- 0.019 |
| **Real -- 200** | 0.462 +/- 0.034 | 0.513 +/- 0.038 |

Baselines (single-shot): majority 0.384  |  position-probe 0.470

**Positive-class metrics @ val-tuned threshold (mean +/- std)** -- for Abg-CoQA paper comparison:

| Config | Precision | Recall | F1 | macro-F1 |
|---|---|---|---|---|
| `syn200_full_context` | 0.384 +/- 0.011 | 0.787 +/- 0.066 | 0.515 +/- 0.016 | 0.411 +/- 0.044 |
| `syn200_question_only` | 0.497 +/- 0.012 | 0.869 +/- 0.031 | 0.632 +/- 0.011 | 0.424 +/- 0.039 |
| `real200_full_context` | 0.457 +/- 0.060 | 0.562 +/- 0.323 | 0.445 +/- 0.089 | 0.460 +/- 0.113 |
| `real200_question_only` | 0.492 +/- 0.005 | 0.976 +/- 0.048 | 0.654 +/- 0.016 | 0.342 +/- 0.018 |

**Per-seed values (every metric; precision/recall/F1/macro-F1 @ val-tuned threshold, PR-AUC threshold-free):**

- `syn200_full_context`:
  - PR-AUC:    [0.423, 0.388, 0.383, 0.413, 0.408]
  - Precision: [0.379, 0.4, 0.369, 0.381, 0.391]
  - Recall:    [0.885, 0.769, 0.795, 0.679, 0.808]
  - F1:        [0.531, 0.526, 0.504, 0.488, 0.527]
  - macro-F1:  [0.348, 0.46, 0.371, 0.451, 0.425]
- `syn200_question_only`:
  - PR-AUC:    [0.523, 0.507, 0.473, 0.518, 0.525]
  - Precision: [0.496, 0.489, 0.489, 0.52, 0.489]
  - Recall:    [0.827, 0.853, 0.92, 0.867, 0.88]
  - F1:        [0.62, 0.621, 0.639, 0.65, 0.629]
  - macro-F1:  [0.445, 0.413, 0.376, 0.488, 0.399]
- `real200_full_context`:
  - PR-AUC:    [0.46, 0.458, 0.505, 0.485, 0.403]
  - Precision: [0.385, 0.467, 0.52, 0.523, 0.389]
  - Recall:    [0.987, 0.269, 0.333, 0.295, 0.923]
  - F1:        [0.554, 0.341, 0.406, 0.377, 0.548]
  - macro-F1:  [0.293, 0.528, 0.566, 0.555, 0.358]
- `real200_question_only`:
  - PR-AUC:    [0.497, 0.463, 0.549, 0.494, 0.565]
  - Precision: [0.493, 0.493, 0.493, 0.482, 0.497]
  - Recall:    [1.0, 1.0, 1.0, 0.88, 1.0]
  - F1:        [0.661, 0.661, 0.661, 0.623, 0.664]
  - macro-F1:  [0.33, 0.33, 0.33, 0.377, 0.345]

Read the +/- bands: non-overlapping => real gap; overlapping => GPU/seed noise. The new test (203 ex / 78 pos) tightens bands vs the old (72 / 21). Lead with threshold-free PR-AUC.