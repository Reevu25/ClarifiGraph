# Ambiguity Detection â€” Multi-seed (K=3) Results (real Abg-CoQA test)

**3 training recipes Ã— 2 inputs**: synthetic **V1** (jitter + hard-negative de-confounding), synthetic **V2** (full priors, no jitter, no hard-negative), and **real** Abg-CoQA â€” all on the SAME 79 stories and the SAME real test. The V1-vs-V2 full-context gap is the headline: does keeping complete context beat the positional de-confounding?

`answerdotai/ModernBERT-base` | max_length=1024 | seeds=[42, 43, 44] | class-weighted CE | sdpa | fp16 | best ckpt by val PR-AUC

**PR-AUC (mean Â± std over 3 seeds)** â€” base rate / random = **0.29**:

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| **Synthetic V1 (jitter)** | 0.349 Â± 0.023 | 0.535 Â± 0.053 |
| **Synthetic V2 (full priors)** | 0.309 Â± 0.026 | 0.427 Â± 0.016 |
| **Real Abg-CoQA** | 0.346 Â± 0.019 | 0.476 Â± 0.020 |

Baselines (single-shot): majority 0.292 Â· position-probe 0.338

Per-seed test PR-AUC:
- `synthetic_full_context`: [0.37, 0.361, 0.316]
- `synthetic_question_only`: [0.471, 0.601, 0.532]
- `v2_full_context`: [0.276, 0.311, 0.339]
- `v2_question_only`: [0.438, 0.405, 0.439]
- `realtrained_full_context`: [0.35, 0.366, 0.32]
- `realtrained_question_only`: [0.488, 0.449, 0.492]

macro-F1 @tuned (mean Â± std):
- `synthetic_full_context`: 0.504 Â± 0.027
- `synthetic_question_only`: 0.538 Â± 0.032
- `v2_full_context`: 0.464 Â± 0.039
- `v2_question_only`: 0.382 Â± 0.010
- `realtrained_full_context`: 0.437 Â± 0.105
- `realtrained_question_only`: 0.425 Â± 0.102

Read the Â± bands: non-overlapping => the gap is real; overlapping => it's within GPU/seed noise. Lead with threshold-free PR-AUC (tiny vals make thresholds noisy).