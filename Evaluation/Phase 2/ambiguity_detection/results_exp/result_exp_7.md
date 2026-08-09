# Ambiguity Detection â€” Multi-seed (K=3) Results (real Abg-CoQA test)

**4 training recipes Ã— 2 inputs**: synthetic **V1** (jitter + hard-negative), synthetic **V2** (full priors, no de-confounding), synthetic **V3** (full priors + matched-depth negatives from the unambiguous dialogues), and **real** Abg-CoQA â€” all on the SAME 79 stories and the SAME real test. Headline: does **V3** (full context, de-confounded by real counterexamples) finally beat **V1** on full-context, where naive **V2** failed?

`answerdotai/ModernBERT-base` | max_length=1024 | seeds=[42, 43, 44] | class-weighted CE | sdpa | fp16 | best ckpt by val PR-AUC

**PR-AUC (mean Â± std over 3 seeds)** â€” base rate / random = **0.29**:

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| **Synthetic V1 (jitter)** | 0.346 Â± 0.029 | 0.597 Â± 0.070 |
| **Synthetic V2 (full priors)** | 0.302 Â± 0.029 | 0.503 Â± 0.157 |
| **Synthetic V3 (matched-depth)** | 0.353 Â± 0.025 | 0.424 Â± 0.048 |
| **Real Abg-CoQA** | 0.404 Â± 0.049 | 0.494 Â± 0.088 |

Baselines (single-shot): majority 0.292 Â· position-probe 0.338

Per-seed test PR-AUC:
- `synthetic_full_context`: [0.314, 0.341, 0.384]
- `synthetic_question_only`: [0.545, 0.697, 0.551]
- `v2_full_context`: [0.342, 0.285, 0.279]
- `v2_question_only`: [0.382, 0.725, 0.402]
- `v3_full_context`: [0.326, 0.386, 0.348]
- `v3_question_only`: [0.426, 0.481, 0.364]
- `realtrained_full_context`: [0.368, 0.474, 0.37]
- `realtrained_question_only`: [0.486, 0.391, 0.605]

macro-F1 @tuned (mean Â± std):
- `synthetic_full_context`: 0.403 Â± 0.039
- `synthetic_question_only`: 0.587 Â± 0.077
- `v2_full_context`: 0.484 Â± 0.040
- `v2_question_only`: 0.406 Â± 0.073
- `v3_full_context`: 0.525 Â± 0.025
- `v3_question_only`: 0.448 Â± 0.030
- `realtrained_full_context`: 0.489 Â± 0.142
- `realtrained_question_only`: 0.457 Â± 0.011

Read the Â± bands: non-overlapping => the gap is real; overlapping => it's within GPU/seed noise. Lead with threshold-free PR-AUC (tiny vals make thresholds noisy).