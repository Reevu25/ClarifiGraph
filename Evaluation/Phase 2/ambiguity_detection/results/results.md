# Ambiguity Detection — Multi-seed (K=3) Results (real Abg-CoQA test)

`answerdotai/ModernBERT-base` | max_length=1024 | seeds=[42, 43, 44] | class-weighted CE | sdpa | fp16 | best ckpt by val PR-AUC

**PR-AUC (mean ± std over 3 seeds)** — base rate / random = **0.29**:

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| **Synthetic** | 0.370 ± 0.034 | 0.540 ± 0.066 |
| **Real Abg-CoQA** | 0.344 ± 0.058 | 0.458 ± 0.083 |

Baselines (single-shot): majority 0.292 · position-probe 0.338

Per-seed test PR-AUC:
- `synthetic_full_context`: [0.328, 0.37, 0.412]
- `synthetic_question_only`: [0.619, 0.458, 0.544]
- `realtrained_full_context`: [0.425, 0.294, 0.312]
- `realtrained_question_only`: [0.572, 0.425, 0.376]

macro-F1 @tuned (mean ± std):
- `synthetic_full_context`: 0.443 ± 0.071
- `synthetic_question_only`: 0.521 ± 0.031
- `realtrained_full_context`: 0.398 ± 0.123
- `realtrained_question_only`: 0.471 ± 0.096

Read the ± bands: non-overlapping => the gap is real; overlapping => it's within GPU/seed noise. Lead with threshold-free PR-AUC (tiny vals make thresholds noisy).