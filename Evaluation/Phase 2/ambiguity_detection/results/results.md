# Ambiguity Detection â€” Results (real Abg-CoQA test, unseen + quality-filtered)

Model: `answerdotai/ModernBERT-base` | max_length=1024 | seed=42 | class-weighted CE | sdpa | fp16 | best ckpt by val PR-AUC

| System | P(pos) | R(pos) | F1(pos) | Macro-F1 | PR-AUC | Acc |
|---|---|---|---|---|---|---|
| Majority class | 0.000 | 0.000 | 0.000 | 0.415 | 0.292 | 0.708 |
| Position-only probe (leakage) | 0.000 | 0.000 | 0.000 | 0.415 | 0.338 | 0.708 |
| Synthetic-trained | full context @0.5 | 0.000 | 0.000 | 0.000 | 0.415 | 0.316 | 0.708 |
| Synthetic-trained | full context @tuned=0.25 | 0.358 | 0.905 | 0.514 | 0.500 | 0.316 | 0.500 |
| Synthetic-trained | question-only @0.5 | 0.417 | 0.714 | 0.526 | 0.488 | 0.438 | 0.491 |
| Synthetic-trained | question-only @tuned=0.49 | 0.405 | 0.714 | 0.517 | 0.467 | 0.438 | 0.472 |
| Real-trained | full context @0.5 | 0.444 | 0.381 | 0.410 | 0.596 | 0.377 | 0.681 |
| Real-trained | full context @tuned=0.36 | 0.308 | 0.952 | 0.465 | 0.336 | 0.377 | 0.361 |
| Real-trained | question-only @0.5 | 0.556 | 0.238 | 0.333 | 0.535 | 0.584 | 0.623 |
| Real-trained | question-only @tuned=0.39 | 0.417 | 0.952 | 0.580 | 0.398 | 0.584 | 0.453 |

**PR-AUC scoreboard (test, base rate = positive rate):**
| Trained on \ Input | Full context | Question-only |
|---|---|---|
| **Synthetic** | 0.316 | 0.438 |
| **Real Abg-CoQA** | 0.377 | 0.584 |

Synthetic models tune the threshold on **synthetic** val, real models on **real** val; both test on the same real Abg-CoQA set. Val sets are tiny (synthetic 37, real 23) so checkpoint selection / thresholds are noisy â€” lead with the threshold-free **PR-AUC**.