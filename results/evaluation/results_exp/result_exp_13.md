# Ambiguity Detection -- Scales 350+400 (K=5 seeds)

Synthetic **V1** (jitter+hard-negative) and **real** Abg-CoQA, trained on scales 350, 400 together in this run, on the **new leakage-free** test (`coqa_abg_test`, 0 pool overlap). Real trained on the same working stories as synthetic at each scale. Cross-scale comparison vs earlier checkpoints (100/150/200) lives in `SCALING_CURVE.md`, not here.

`answerdotai/ModernBERT-base` | max_length=1024 | seeds=[42, 43, 44, 45, 46] | class-weighted CE | sdpa | fp16 | best ckpt by val PR-AUC

**PR-AUC (mean +/- std over 5 seeds)** -- base rate / random = **0.38**:

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| **Synthetic -- 350** | 0.413 +/- 0.023 | 0.520 +/- 0.033 |
| **Real -- 350** | 0.474 +/- 0.061 | 0.542 +/- 0.031 |
| **Synthetic -- 400** | 0.416 +/- 0.017 | 0.551 +/- 0.023 |
| **Real -- 400** | 0.482 +/- 0.032 | 0.498 +/- 0.027 |

Baselines (single-shot): majority 0.384  |  position-probe 0.470

**Positive-class metrics @ val-tuned threshold (mean +/- std)** -- for Abg-CoQA paper comparison:

| Config | Precision | Recall | F1 | macro-F1 |
|---|---|---|---|---|
| `syn350_full_context` | 0.394 +/- 0.004 | 0.769 +/- 0.082 | 0.520 +/- 0.020 | 0.443 +/- 0.027 |
| `syn350_question_only` | 0.496 +/- 0.014 | 0.824 +/- 0.127 | 0.616 +/- 0.050 | 0.441 +/- 0.027 |
| `real350_full_context` | 0.409 +/- 0.022 | 0.785 +/- 0.140 | 0.532 +/- 0.021 | 0.444 +/- 0.095 |
| `real350_question_only` | 0.488 +/- 0.008 | 0.928 +/- 0.050 | 0.639 +/- 0.017 | 0.364 +/- 0.027 |
| `syn400_full_context` | 0.385 +/- 0.016 | 0.762 +/- 0.063 | 0.510 +/- 0.018 | 0.422 +/- 0.050 |
| `syn400_question_only` | 0.492 +/- 0.009 | 0.848 +/- 0.029 | 0.622 +/- 0.008 | 0.422 +/- 0.035 |
| `real400_full_context` | 0.399 +/- 0.025 | 0.928 +/- 0.085 | 0.555 +/- 0.007 | 0.358 +/- 0.098 |
| `real400_question_only` | 0.491 +/- 0.004 | 0.965 +/- 0.026 | 0.650 +/- 0.006 | 0.346 +/- 0.028 |

**Per-seed values (every metric; precision/recall/F1/macro-F1 @ val-tuned threshold, PR-AUC threshold-free):**

- `syn350_full_context`:
  - PR-AUC:    [0.435, 0.395, 0.396, 0.392, 0.446]
  - Precision: [0.392, 0.401, 0.391, 0.393, 0.394]
  - Recall:    [0.718, 0.885, 0.846, 0.731, 0.667]
  - F1:        [0.507, 0.552, 0.534, 0.511, 0.495]
  - macro-F1:  [0.459, 0.417, 0.406, 0.458, 0.477]
- `syn350_question_only`:
  - PR-AUC:    [0.458, 0.538, 0.533, 0.522, 0.551]
  - Precision: [0.473, 0.512, 0.493, 0.496, 0.507]
  - Recall:    [0.573, 0.853, 0.88, 0.893, 0.92]
  - F1:        [0.518, 0.64, 0.632, 0.638, 0.654]
  - macro-F1:  [0.469, 0.474, 0.411, 0.415, 0.435]
- `real350_full_context`:
  - PR-AUC:    [0.389, 0.549, 0.534, 0.471, 0.427]
  - Precision: [0.376, 0.392, 0.419, 0.421, 0.439]
  - Recall:    [0.897, 0.974, 0.795, 0.615, 0.641]
  - F1:        [0.53, 0.559, 0.549, 0.5, 0.521]
  - macro-F1:  [0.329, 0.332, 0.491, 0.526, 0.545]
- `real350_question_only`:
  - PR-AUC:    [0.536, 0.554, 0.572, 0.486, 0.563]
  - Precision: [0.483, 0.478, 0.493, 0.5, 0.486]
  - Recall:    [0.947, 0.853, 1.0, 0.947, 0.893]
  - F1:        [0.64, 0.612, 0.661, 0.654, 0.629]
  - macro-F1:  [0.332, 0.38, 0.33, 0.396, 0.38]
- `syn400_full_context`:
  - PR-AUC:    [0.429, 0.44, 0.399, 0.417, 0.393]
  - Precision: [0.394, 0.366, 0.379, 0.411, 0.372]
  - Recall:    [0.718, 0.718, 0.885, 0.744, 0.744]
  - F1:        [0.509, 0.485, 0.531, 0.53, 0.496]
  - macro-F1:  [0.464, 0.402, 0.348, 0.489, 0.405]
- `syn400_question_only`:
  - PR-AUC:    [0.531, 0.559, 0.567, 0.518, 0.581]
  - Precision: [0.482, 0.484, 0.496, 0.489, 0.508]
  - Recall:    [0.893, 0.827, 0.813, 0.867, 0.84]
  - F1:        [0.626, 0.611, 0.616, 0.625, 0.633]
  - macro-F1:  [0.369, 0.414, 0.45, 0.406, 0.469]
- `real400_full_context`:
  - PR-AUC:    [0.489, 0.519, 0.433, 0.511, 0.457]
  - Precision: [0.382, 0.448, 0.387, 0.39, 0.386]
  - Recall:    [0.974, 0.769, 0.987, 0.91, 1.0]
  - F1:        [0.549, 0.566, 0.556, 0.546, 0.557]
  - macro-F1:  [0.29, 0.546, 0.301, 0.369, 0.287]
- `real400_question_only`:
  - PR-AUC:    [0.481, 0.488, 0.552, 0.481, 0.488]
  - Precision: [0.49, 0.496, 0.493, 0.486, 0.487]
  - Recall:    [0.973, 0.92, 1.0, 0.96, 0.973]
  - F1:        [0.652, 0.645, 0.661, 0.646, 0.649]
  - macro-F1:  [0.338, 0.4, 0.33, 0.335, 0.324]

Read the +/- bands: non-overlapping => real gap; overlapping => GPU/seed noise. The new test (203 ex / 78 pos) tightens bands vs the old (72 / 21). Lead with threshold-free PR-AUC.