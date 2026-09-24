# Ambiguity Detection -- Volume-Matched Synthetic, all scales, K=5 seeds

Synthetic **V1**, train subsampled to REAL's own example count at each scale x input mode (diversified round-robin by story, not a plain cutoff -- see the intro markdown cell). Compare these rows against `syn_<scale>` (full volume) and `real_<scale>` in `SCALING_CURVE.md`'s master table: if `synMATCHED` lands near `real`, volume explains the gap; if it stays near full-volume `syn`, it doesn't.

`answerdotai/ModernBERT-base` | max_length=1024 | class-weighted CE | sdpa | fp16 | best ckpt by val PR-AUC | match_seed=20260821

**70/70 trainings completed in 2.51h** -- full grid completed.

**PR-AUC (mean +/- std)** -- base rate / random = **0.38**:

| Trained on (matched N) | Full context | Question-only |
|---|---|---|
| **synMATCHED100** (full N=201, qonly N=138) | 0.457 +/- 0.026 | 0.392 +/- 0.020 |
| **synMATCHED150** (full N=327, qonly N=226) | 0.463 +/- 0.069 | 0.398 +/- 0.033 |
| **synMATCHED200** (full N=424, qonly N=297) | 0.390 +/- 0.026 | 0.409 +/- 0.014 |
| **synMATCHED250** (full N=526, qonly N=370) | 0.411 +/- 0.062 | 0.399 +/- 0.016 |
| **synMATCHED300** (full N=631, qonly N=442) | 0.411 +/- 0.052 | 0.400 +/- 0.020 |
| **synMATCHED350** (full N=738, qonly N=519) | 0.416 +/- 0.046 | 0.407 +/- 0.014 |
| **synMATCHED400** (full N=817, qonly N=575) | 0.400 +/- 0.027 | 0.413 +/- 0.020 |

Baselines (single-shot): majority 0.384  |  position-probe 0.470

**Positive-class metrics @ val-tuned threshold (mean +/- std)**:

| Config | Precision | Recall | F1 | macro-F1 |
|---|---|---|---|---|
| `synMATCHED100_full_context` | 0.445 +/- 0.049 | 0.556 +/- 0.138 | 0.482 +/- 0.041 | 0.536 +/- 0.031 |
| `synMATCHED100_question_only` | 0.383 +/- 0.031 | 0.546 +/- 0.240 | 0.427 +/- 0.093 | 0.453 +/- 0.053 |
| `synMATCHED150_full_context` | 0.394 +/- 0.028 | 0.669 +/- 0.131 | 0.488 +/- 0.041 | 0.456 +/- 0.058 |
| `synMATCHED150_question_only` | 0.380 +/- 0.007 | 0.851 +/- 0.094 | 0.524 +/- 0.020 | 0.361 +/- 0.053 |
| `synMATCHED200_full_context` | 0.395 +/- 0.012 | 0.818 +/- 0.094 | 0.531 +/- 0.025 | 0.423 +/- 0.044 |
| `synMATCHED200_question_only` | 0.387 +/- 0.016 | 0.572 +/- 0.255 | 0.435 +/- 0.098 | 0.447 +/- 0.066 |
| `synMATCHED250_full_context` | 0.391 +/- 0.019 | 0.841 +/- 0.085 | 0.532 +/- 0.017 | 0.393 +/- 0.079 |
| `synMATCHED250_question_only` | 0.380 +/- 0.008 | 0.790 +/- 0.044 | 0.513 +/- 0.014 | 0.402 +/- 0.024 |
| `synMATCHED300_full_context` | 0.394 +/- 0.024 | 0.762 +/- 0.095 | 0.517 +/- 0.027 | 0.437 +/- 0.068 |
| `synMATCHED300_question_only` | 0.394 +/- 0.008 | 0.813 +/- 0.050 | 0.531 +/- 0.013 | 0.429 +/- 0.027 |
| `synMATCHED350_full_context` | 0.389 +/- 0.022 | 0.779 +/- 0.082 | 0.518 +/- 0.030 | 0.425 +/- 0.050 |
| `synMATCHED350_question_only` | 0.389 +/- 0.004 | 0.872 +/- 0.088 | 0.537 +/- 0.014 | 0.379 +/- 0.061 |
| `synMATCHED400_full_context` | 0.392 +/- 0.027 | 0.726 +/- 0.212 | 0.489 +/- 0.063 | 0.408 +/- 0.063 |
| `synMATCHED400_question_only` | 0.391 +/- 0.012 | 0.846 +/- 0.090 | 0.533 +/- 0.020 | 0.396 +/- 0.067 |

**Wall-clock per config:**

| Config | n seeds | total | mean/seed |
|---|---|---|---|
| `synMATCHED400_full_context` | 5 | 19.1 min | 229s |
| `synMATCHED350_full_context` | 5 | 16.7 min | 200s |
| `synMATCHED300_full_context` | 5 | 15.4 min | 185s |
| `synMATCHED400_question_only` | 5 | 12.7 min | 152s |
| `synMATCHED350_question_only` | 5 | 12.3 min | 148s |
| `synMATCHED250_full_context` | 5 | 12.1 min | 145s |
| `synMATCHED300_question_only` | 5 | 11.1 min | 134s |
| `synMATCHED200_full_context` | 5 | 10.9 min | 130s |
| `synMATCHED250_question_only` | 5 | 9.1 min | 109s |
| `synMATCHED150_full_context` | 5 | 8.6 min | 103s |
| `synMATCHED200_question_only` | 5 | 8.0 min | 96s |
| `synMATCHED150_question_only` | 5 | 5.6 min | 67s |
| `synMATCHED100_full_context` | 5 | 5.4 min | 65s |
| `synMATCHED100_question_only` | 5 | 3.9 min | 47s |

**Per-seed values (PR-AUC threshold-free; P/R/F1/macro-F1 @ val-tuned threshold):**

- `synMATCHED100_full_context` (seeds [42, 43, 44, 45, 46]):
  - PR-AUC:    [0.438, 0.418, 0.488, 0.478, 0.463]
  - Precision: [0.422, 0.419, 0.544, 0.424, 0.417]
  - Recall:    [0.449, 0.5, 0.397, 0.756, 0.679]
  - F1:        [0.435, 0.456, 0.459, 0.544, 0.517]
  - macro-F1:  [0.532, 0.53, 0.595, 0.51, 0.512]
- `synMATCHED100_question_only` (seeds [42, 43, 44, 45, 46]):
  - PR-AUC:    [0.424, 0.367, 0.378, 0.386, 0.403]
  - Precision: [0.402, 0.35, 0.398, 0.345, 0.423]
  - Recall:    [0.628, 0.269, 0.897, 0.654, 0.282]
  - F1:        [0.49, 0.304, 0.551, 0.451, 0.338]
  - macro-F1:  [0.497, 0.473, 0.401, 0.381, 0.513]
- `synMATCHED150_full_context` (seeds [42, 43, 44, 45, 46]):
  - PR-AUC:    [0.555, 0.43, 0.49, 0.489, 0.349]
  - Precision: [0.421, 0.358, 0.427, 0.395, 0.367]
  - Recall:    [0.756, 0.731, 0.41, 0.744, 0.705]
  - F1:        [0.541, 0.481, 0.418, 0.516, 0.482]
  - macro-F1:  [0.505, 0.377, 0.533, 0.457, 0.41]
- `synMATCHED150_question_only` (seeds [42, 43, 44, 45, 46]):
  - PR-AUC:    [0.367, 0.375, 0.46, 0.396, 0.391]
  - Precision: [0.384, 0.367, 0.378, 0.385, 0.384]
  - Recall:    [0.679, 0.885, 0.833, 0.949, 0.91]
  - F1:        [0.491, 0.519, 0.52, 0.548, 0.54]
  - macro-F1:  [0.456, 0.302, 0.375, 0.326, 0.347]
- `synMATCHED200_full_context` (seeds [42, 43, 44, 45, 46]):
  - PR-AUC:    [0.4, 0.378, 0.378, 0.359, 0.435]
  - Precision: [0.386, 0.386, 0.399, 0.387, 0.416]
  - Recall:    [0.654, 0.872, 0.936, 0.833, 0.795]
  - F1:        [0.486, 0.535, 0.559, 0.528, 0.546]
  - macro-F1:  [0.467, 0.38, 0.383, 0.402, 0.485]
- `synMATCHED200_question_only` (seeds [42, 43, 44, 45, 46]):
  - PR-AUC:    [0.432, 0.417, 0.403, 0.396, 0.395]
  - Precision: [0.394, 0.376, 0.409, 0.362, 0.396]
  - Recall:    [0.692, 0.91, 0.231, 0.321, 0.705]
  - F1:        [0.502, 0.532, 0.295, 0.34, 0.507]
  - macro-F1:  [0.471, 0.316, 0.496, 0.483, 0.47]
- `synMATCHED250_full_context` (seeds [42, 43, 44, 45, 46]):
  - PR-AUC:    [0.47, 0.437, 0.474, 0.347, 0.327]
  - Precision: [0.426, 0.394, 0.375, 0.38, 0.378]
  - Recall:    [0.744, 0.91, 0.962, 0.833, 0.756]
  - F1:        [0.542, 0.55, 0.54, 0.522, 0.504]
  - macro-F1:  [0.516, 0.383, 0.27, 0.382, 0.415]
- `synMATCHED250_question_only` (seeds [42, 43, 44, 45, 46]):
  - PR-AUC:    [0.419, 0.413, 0.382, 0.378, 0.403]
  - Precision: [0.387, 0.369, 0.391, 0.378, 0.374]
  - Recall:    [0.808, 0.795, 0.808, 0.833, 0.705]
  - F1:        [0.523, 0.504, 0.527, 0.52, 0.489]
  - macro-F1:  [0.413, 0.371, 0.425, 0.375, 0.427]
- `synMATCHED300_full_context` (seeds [42, 43, 44, 45, 46]):
  - PR-AUC:    [0.36, 0.404, 0.383, 0.4, 0.51]
  - Precision: [0.375, 0.383, 0.402, 0.374, 0.438]
  - Recall:    [0.731, 0.885, 0.603, 0.821, 0.769]
  - F1:        [0.496, 0.535, 0.482, 0.514, 0.558]
  - macro-F1:  [0.418, 0.362, 0.502, 0.372, 0.53]
- `synMATCHED300_question_only` (seeds [42, 43, 44, 45, 46]):
  - PR-AUC:    [0.39, 0.43, 0.383, 0.382, 0.417]
  - Precision: [0.382, 0.405, 0.389, 0.4, 0.396]
  - Recall:    [0.808, 0.846, 0.833, 0.718, 0.859]
  - F1:        [0.519, 0.548, 0.531, 0.514, 0.543]
  - macro-F1:  [0.4, 0.444, 0.408, 0.475, 0.416]
- `synMATCHED350_full_context` (seeds [42, 43, 44, 45, 46]):
  - PR-AUC:    [0.398, 0.41, 0.484, 0.443, 0.346]
  - Precision: [0.389, 0.365, 0.427, 0.368, 0.395]
  - Recall:    [0.718, 0.744, 0.782, 0.718, 0.936]
  - F1:        [0.505, 0.489, 0.552, 0.487, 0.555]
  - macro-F1:  [0.453, 0.387, 0.508, 0.408, 0.368]
- `synMATCHED350_question_only` (seeds [42, 43, 44, 45, 46]):
  - PR-AUC:    [0.432, 0.408, 0.403, 0.389, 0.401]
  - Precision: [0.394, 0.386, 0.392, 0.384, 0.391]
  - Recall:    [0.808, 0.91, 0.744, 1.0, 0.897]
  - F1:        [0.529, 0.542, 0.513, 0.555, 0.545]
  - macro-F1:  [0.431, 0.354, 0.451, 0.278, 0.38]
- `synMATCHED400_full_context` (seeds [42, 43, 44, 45, 46]):
  - PR-AUC:    [0.415, 0.445, 0.395, 0.374, 0.373]
  - Precision: [0.375, 0.444, 0.379, 0.376, 0.385]
  - Recall:    [0.769, 0.308, 0.885, 0.833, 0.833]
  - F1:        [0.504, 0.364, 0.531, 0.518, 0.526]
  - macro-F1:  [0.401, 0.529, 0.348, 0.369, 0.395]
- `synMATCHED400_question_only` (seeds [42, 43, 44, 45, 46]):
  - PR-AUC:    [0.402, 0.424, 0.382, 0.442, 0.414]
  - Precision: [0.384, 0.391, 0.412, 0.376, 0.392]
  - Recall:    [1.0, 0.846, 0.846, 0.821, 0.718]
  - F1:        [0.555, 0.534, 0.555, 0.516, 0.507]
  - macro-F1:  [0.278, 0.406, 0.462, 0.378, 0.459]