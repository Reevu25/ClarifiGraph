# Ambiguity Detection — Real-Data Results

We fine-tuned **ModernBERT** on our synthetic data and tested it on **real, human-labeled Abg-CoQA** data (72 turns from 28 stories the model never saw in training). We trained two versions to see what matters: **full-conversation** (sees the whole dialogue) and **question-only** (sees just the current turn).

**PR-AUC** = how well the model *ranks* ambiguous turns above non-ambiguous ones, independent of any cutoff (higher is better; **0.29 = random guessing** on this set). It's the fair metric here because the models over-predict "ambiguous" at a raw 0.5 cutoff, which distorts accuracy/F1.

| System | PR-AUC | What it is |
|---|---|---|
| Majority / random | 0.29 | No-skill baseline that always predicts the more common label ("not ambiguous"). This is the score any real model must clear to show it learned anything at all. |
| Position-only probe | 0.34 | A tiny model given only the conversation's *shape* — the number of turns — and never the actual words. It checks whether the label can be guessed from structure alone (a shortcut); a real model beating it means it's using meaning, not counting turns. |
| ModernBERT (full conversation) | 0.40 | Our fine-tuned encoder that reads the whole dialogue — the story, every prior question/answer turn, and the current turn — before deciding if the current turn is ambiguous. |
| **ModernBERT (question-only)** | **0.60** | The same encoder, but trained and tested on just the story + the current turn, with the dialogue history removed. Isolates how much signal the turn itself carries. |

**Takeaways:**
- **Synthetic training transfers to real data.** Both models beat the floor (0.29) and the cheat-check (0.34) on *real human labels* over *unseen stories* — so the data we generate teaches something genuinely useful, not just patterns of our own pipeline.
- **Surprise: the question-only model transfers best (0.60 vs 0.40).** On our own synthetic data the full-conversation model was near-perfect (~0.90), but that edge collapses on real dialogues — it over-fit to our synthetic conversation *style*. The plain question signal is what generalizes. Useful direction: our synthetic *context* is the weakest-transferring part.
- **Caveat:** 72 test turns is small, so numbers are noisy. Next steps: more real test data + a larger (and more realistic-context) synthetic training set.
