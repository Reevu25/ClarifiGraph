# Ambiguity Detection -- Scales 250+300 (K=5 seeds)

Synthetic **V1** (jitter+hard-negative) and **real** Abg-CoQA, trained on scales 250, 300 together in this run, on the **new leakage-free** test (`coqa_abg_test`, 0 pool overlap). Real trained on the same working stories as synthetic at each scale. Cross-scale comparison vs earlier checkpoints (100/150/200) lives in `SCALING_CURVE.md`, not here.

`answerdotai/ModernBERT-base` | max_length=1024 | seeds=[42, 43, 44, 45, 46] | class-weighted CE | sdpa | fp16 | best ckpt by val PR-AUC

**PR-AUC (mean +/- std over 5 seeds)** -- base rate / random = **0.38**:

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| **Synthetic -- 250** | 0.419 +/- 0.038 | 0.538 +/- 0.029 |
| **Real -- 250** | 0.439 +/- 0.012 | 0.542 +/- 0.016 |
| **Synthetic -- 300** | 0.424 +/- 0.031 | 0.558 +/- 0.024 |
| **Real -- 300** | 0.427 +/- 0.047 | 0.516 +/- 0.013 |

Baselines (single-shot): majority 0.384  |  position-probe 0.470

**Positive-class metrics @ val-tuned threshold (mean +/- std)** -- for Abg-CoQA paper comparison:

| Config | Precision | Recall | F1 | macro-F1 |
|---|---|---|---|---|
| `syn250_full_context` | 0.396 +/- 0.013 | 0.769 +/- 0.023 | 0.523 +/- 0.011 | 0.450 +/- 0.033 |
| `syn250_question_only` | 0.486 +/- 0.004 | 0.861 +/- 0.036 | 0.622 +/- 0.011 | 0.401 +/- 0.023 |
| `real250_full_context` | 0.400 +/- 0.027 | 0.772 +/- 0.109 | 0.523 +/- 0.024 | 0.435 +/- 0.095 |
| `real250_question_only` | 0.498 +/- 0.009 | 0.968 +/- 0.033 | 0.658 +/- 0.003 | 0.370 +/- 0.049 |
| `syn300_full_context` | 0.395 +/- 0.007 | 0.785 +/- 0.064 | 0.525 +/- 0.011 | 0.439 +/- 0.040 |
| `syn300_question_only` | 0.491 +/- 0.005 | 0.835 +/- 0.042 | 0.618 +/- 0.009 | 0.425 +/- 0.034 |
| `real300_full_context` | 0.390 +/- 0.014 | 0.936 +/- 0.041 | 0.550 +/- 0.012 | 0.342 +/- 0.062 |
| `real300_question_only` | 0.491 +/- 0.003 | 0.944 +/- 0.055 | 0.645 +/- 0.016 | 0.362 +/- 0.029 |

**Per-seed values (every metric; precision/recall/F1/macro-F1 @ val-tuned threshold, PR-AUC threshold-free):**

- `syn250_full_context`:
  - PR-AUC:    [0.377, 0.372, 0.436, 0.465, 0.446]
  - Precision: [0.391, 0.38, 0.413, 0.389, 0.409]
  - Recall:    [0.756, 0.808, 0.756, 0.744, 0.782]
  - F1:        [0.515, 0.516, 0.534, 0.511, 0.537]
  - macro-F1:  [0.444, 0.394, 0.489, 0.445, 0.475]
- `syn250_question_only`:
  - PR-AUC:    [0.566, 0.554, 0.554, 0.531, 0.485]
  - Precision: [0.482, 0.493, 0.488, 0.481, 0.489]
  - Recall:    [0.907, 0.893, 0.813, 0.827, 0.867]
  - F1:        [0.63, 0.635, 0.61, 0.608, 0.625]
  - macro-F1:  [0.36, 0.404, 0.43, 0.404, 0.406]
- `real250_full_context`:
  - PR-AUC:    [0.428, 0.44, 0.433, 0.461, 0.431]
  - Precision: [0.402, 0.423, 0.366, 0.435, 0.374]
  - Recall:    [0.603, 0.808, 0.859, 0.692, 0.897]
  - F1:        [0.482, 0.555, 0.513, 0.535, 0.528]
  - macro-F1:  [0.502, 0.495, 0.319, 0.537, 0.321]
- `real250_question_only`:
  - PR-AUC:    [0.552, 0.522, 0.562, 0.551, 0.526]
  - Precision: [0.515, 0.497, 0.497, 0.49, 0.493]
  - Recall:    [0.907, 0.96, 1.0, 0.987, 0.987]
  - F1:        [0.657, 0.655, 0.664, 0.655, 0.658]
  - macro-F1:  [0.463, 0.375, 0.345, 0.327, 0.342]
- `syn300_full_context`:
  - PR-AUC:    [0.429, 0.401, 0.382, 0.474, 0.432]
  - Precision: [0.399, 0.389, 0.385, 0.405, 0.399]
  - Recall:    [0.756, 0.897, 0.795, 0.769, 0.705]
  - F1:        [0.522, 0.543, 0.519, 0.531, 0.509]
  - macro-F1:  [0.461, 0.373, 0.415, 0.471, 0.476]
- `syn300_question_only`:
  - PR-AUC:    [0.548, 0.558, 0.59, 0.521, 0.574]
  - Precision: [0.492, 0.482, 0.496, 0.496, 0.488]
  - Recall:    [0.813, 0.907, 0.853, 0.787, 0.813]
  - F1:        [0.613, 0.63, 0.627, 0.608, 0.61]
  - macro-F1:  [0.44, 0.36, 0.434, 0.459, 0.43]
- `real300_full_context`:
  - PR-AUC:    [0.389, 0.37, 0.504, 0.438, 0.436]
  - Precision: [0.382, 0.374, 0.415, 0.383, 0.395]
  - Recall:    [0.91, 0.949, 0.872, 0.962, 0.987]
  - F1:        [0.538, 0.536, 0.562, 0.547, 0.564]
  - macro-F1:  [0.339, 0.276, 0.458, 0.304, 0.335]
- `real300_question_only`:
  - PR-AUC:    [0.514, 0.5, 0.514, 0.51, 0.541]
  - Precision: [0.493, 0.493, 0.493, 0.49, 0.485]
  - Recall:    [0.92, 1.0, 1.0, 0.947, 0.853]
  - F1:        [0.642, 0.661, 0.661, 0.645, 0.618]
  - macro-F1:  [0.388, 0.33, 0.33, 0.358, 0.402]

Read the +/- bands: non-overlapping => real gap; overlapping => GPU/seed noise. The new test (203 ex / 78 pos) tightens bands vs the old (72 / 21). Lead with threshold-free PR-AUC.