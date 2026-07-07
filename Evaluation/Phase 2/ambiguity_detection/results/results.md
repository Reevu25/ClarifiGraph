# Ambiguity Detection â€” Iteration 1 Results (test split)

Model: `answerdotai/ModernBERT-base` | max_length=1024 | seed=42 | class-weighted CE | sdpa | fp16

| System | P(pos) | R(pos) | F1(pos) | Macro-F1 | PR-AUC | Acc |
|---|---|---|---|---|---|---|
| Majority class | 0.000 | 0.000 | 0.000 | 0.373 | 0.405 | 0.595 |
| Position-only probe (leakage) | 0.467 | 0.467 | 0.467 | 0.552 | 0.464 | 0.568 |
| ModernBERT (target-only ablation) @0.5 | 0.375 | 0.400 | 0.387 | 0.473 | 0.423 | 0.486 |
| ModernBERT (target-only ablation) @tuned=0.51 | 0.357 | 0.333 | 0.345 | 0.461 | 0.423 | 0.486 |
| ModernBERT (full context) @0.5 | 0.462 | 0.400 | 0.429 | 0.540 | 0.573 | 0.568 |
| ModernBERT (full context) @tuned=0.34 | 0.417 | 1.000 | 0.588 | 0.338 | 0.573 | 0.432 |

Confusion matrix â€” full context, test @0.5: `{'tn': 15, 'fp': 7, 'fn': 9, 'tp': 6}`

Thresholds tuned on the validation split (F1-optimal); test never touched for tuning.