# Ambiguity Detection â€” Iteration 1 Results (real Abg-CoQA test, unseen + quality-filtered)

Model: `answerdotai/ModernBERT-base` | max_length=1024 | seed=42 | class-weighted CE | sdpa | fp16

| System | P(pos) | R(pos) | F1(pos) | Macro-F1 | PR-AUC | Acc |
|---|---|---|---|---|---|---|
| Majority class | 0.000 | 0.000 | 0.000 | 0.415 | 0.292 | 0.708 |
| Position-only probe (leakage) | 0.000 | 0.000 | 0.000 | 0.415 | 0.338 | 0.708 |
| ModernBERT (target-only ablation) @0.5 | 0.396 | 1.000 | 0.568 | 0.284 | 0.596 | 0.396 |
| ModernBERT (target-only ablation) @tuned=0.77 | 0.474 | 0.857 | 0.610 | 0.560 | 0.596 | 0.566 |
| ModernBERT (full context) @0.5 | 0.315 | 0.810 | 0.453 | 0.430 | 0.401 | 0.431 |
| ModernBERT (full context) @tuned=0.60 | 0.315 | 0.810 | 0.453 | 0.430 | 0.401 | 0.431 |

Confusion matrix â€” full context, test @0.5: `{'tn': 14, 'fp': 37, 'fn': 4, 'tp': 17}`

Thresholds tuned on the **synthetic** val split (F1-optimal); the real Abg-CoQA test is never touched for tuning. Because val is synthetic and test is real, prefer the @0.5 numbers; the tuned-threshold row may not transfer across that domain gap.