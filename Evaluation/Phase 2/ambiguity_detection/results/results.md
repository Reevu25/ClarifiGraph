# Ambiguity Detection â€” Iteration 1 Results (real Abg-CoQA test, unseen + quality-filtered)

Model: `answerdotai/ModernBERT-base` | max_length=1024 | seed=42 | class-weighted CE | sdpa | fp16

| System | P(pos) | R(pos) | F1(pos) | Macro-F1 | PR-AUC | Acc |
|---|---|---|---|---|---|---|
| Majority class | 0.000 | 0.000 | 0.000 | 0.415 | 0.292 | 0.708 |
| Position-only probe (leakage) | 0.000 | 0.000 | 0.000 | 0.415 | 0.338 | 0.708 |
| ModernBERT (target-only ablation) @0.5 | 0.388 | 0.905 | 0.543 | 0.327 | 0.494 | 0.396 |
| ModernBERT (target-only ablation) @tuned=0.84 | 0.372 | 0.762 | 0.500 | 0.369 | 0.494 | 0.396 |
| ModernBERT (full context) @0.5 | 0.316 | 0.857 | 0.462 | 0.413 | 0.423 | 0.417 |
| ModernBERT (full context) @tuned=0.54 | 0.309 | 0.810 | 0.447 | 0.415 | 0.423 | 0.417 |

Confusion matrix â€” full context, test @0.5: `{'tn': 12, 'fp': 39, 'fn': 3, 'tp': 18}`

Thresholds tuned on the **synthetic** val split (F1-optimal); the real Abg-CoQA test is never touched for tuning. Because val is synthetic and test is real, prefer the @0.5 numbers; the tuned-threshold row may not transfer across that domain gap.