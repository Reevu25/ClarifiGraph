# ClarifiGraph — Ambiguity Detection: Training Methodology

> **Exp 1–15 record — does not match the code in this repo.** This describes the Exp 1–15 notebook
> (`kaggle/ambiguity_modernbert_train.ipynb`, not included in this repo). The training method of
> the current Exp 16–20 notebooks is in `../docs/training_method.md`.

What actually drives the model during training, which checkpoint gets kept, how the decision
threshold is picked, and what gets reported at the end — pulled directly from the Kaggle
notebook (`kaggle/ambiguity_modernbert_train.ipynb`), not from memory. Three genuinely
**separate** optimization points exist in the pipeline; conflating them is the easiest way to
misread a result table, so this doc keeps them apart explicitly.

## Summary — which metric optimizes what

| Stage | Optimizes | Metric used | Computed on |
|---|---|---|---|
| Gradient descent | Model weights | Class-weighted cross-entropy loss | train |
| Checkpoint choice | Which epoch's weights to keep | **PR-AUC** | val |
| Early stopping | When to stop training | PR-AUC (same signal, patience = 2) | val |
| Threshold tuning | The 0/1 cutoff on probabilities | Positive-class **F1** | val |
| Final reporting | *(nothing — read-only)* | PR-AUC, precision/recall/F1/macro-F1 @ both thresholds | test |

Nothing about precision, recall, macro-F1, or accuracy ever influences training or checkpoint
selection — they're purely reported at the end, computed on the held-out test set using the
threshold tuned on val (never on test, so no test-set leakage into that choice).

---

## 1. Loss — what drives every gradient step

**Class-weighted cross-entropy**, not plain CE:

```python
def class_weights_for(rows):
    labels = np.array([r["label"] for r in rows])
    counts = np.bincount(labels, minlength=2)
    weights = len(labels) / (2.0 * counts)          # inverse-frequency per class
    return torch.tensor(weights, dtype=torch.float32)

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits.float(), labels, weight=self.class_weights.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss
```

Ambiguous (the positive label) is the minority class in every split (base rate ≈ 0.38–0.40
across the current test/train sets), so plain CE would let the model coast toward always
predicting "not ambiguous." Inverse-frequency weighting (`weight = N / (2 × class_count)`)
scales each class's loss contribution up in proportion to how rare it is, so a positive-class
error costs the model more than a negative-class error of the same confidence. This is the
**only** thing that shapes the weights during backprop — nothing else in this document touches
training itself; everything below happens either between epochs (checkpoint choice) or entirely
after training finishes (threshold tuning, reporting).

Model + tokenization details that don't affect optimization directly but set the frame:
- `answerdotai/ModernBERT-base`, `attn_implementation="sdpa"` (FlashAttention-2 unsupported on
  Kaggle's T4/P100), `resize_token_embeddings` after adding the `[CTX]`/`[USR]`/`[ASST]` special
  tokens.
- `max_length` set via a token-length audit (99th-percentile of the training corpus) — see the
  notebook's length-audit cell, not part of the loss/selection story.
- `learning_rate=5e-5`, `weight_decay=0.01`, effective batch size `8 × 2 (grad accum) ×
  num_gpus`, `EPOCHS=5` cap, `fp16=True`.

## 2. Checkpoint selection — which epoch's weights survive

```python
TrainingArguments(
    eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model="pr_auc", greater_is_better=True,
    ...
)
callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
```

After every epoch the trainer evaluates on the **validation set** and computes **PR-AUC**
(average precision — threshold-free, via `average_precision_score`). Only the checkpoint with
the single highest val PR-AUC across all epochs is kept (`save_total_limit=1` deletes the
rest as training proceeds); training stops early if val PR-AUC hasn't improved for 2
consecutive epochs.

**Why PR-AUC and not F1@0.5 or macro-F1** (the design rationale, from the notebook's own
comment):
- **F1@0.5** conflates ranking quality with calibration at one arbitrary cutoff — two
  checkpoints with identical underlying ranking ability can post very different F1@0.5 scores
  depending on where their probabilities happen to sit relative to 0.5.
- **macro-F1** weights the easy negative class equally with the positive class, diluting the
  exact signal (positive-class detection quality) the task cares about.
- **PR-AUC** sidesteps both: it scores the model's ranking of ambiguous-vs-not directly,
  independent of any threshold, and matches the paper's headline metric — so checkpoint
  selection and the number ultimately reported are the same quantity, not two different lenses.

## 3. Threshold tuning — a separate optimization, after training

```python
def tune_threshold(y_val, p_val):
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.argmax(f1s))])
```

Once the best checkpoint is fixed (step 2 is done and frozen), a **second, independent**
tuning pass picks the classification threshold — i.e. the probability cutoff above which a
turn is called "ambiguous" — that maximizes **positive-class F1 on the validation set**, via a
brute-force argmax over every threshold on the val precision-recall curve. That *same* tuned
threshold is then applied to the test set (never re-tuned on test).

This is why every result table in `experiment_ledger.md` / `scaling_curve.md` reports two regimes:
- **`@0.5`** — the naive default threshold, kept only as a reference point.
- **`@tuned`** — the val-optimized threshold; this is what the reported precision, recall, F1,
  and macro-F1 numbers in the paper-comparison tables actually use.

## 4. What gets computed at each split, and why test is never touched early

```python
def metrics_at(y_true, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_true, preds, average="binary", pos_label=1)
    return {"precision_pos": p, "recall_pos": r, "f1_pos": f1,
            "macro_f1": f1_score(y_true, preds, average="macro"),
            "accuracy": (preds == y_true).mean(),
            "pr_auc": average_precision_score(y_true, probs), ...}
```

| Split | Used for | Never used for |
|---|---|---|
| **train** | Gradient updates (loss) | Any metric reporting |
| **val** | Checkpoint selection (PR-AUC), early stopping, threshold tuning (F1) | Final reported numbers |
| **test** | Final reported numbers only, at both `@0.5` and `@tuned` | Any selection or tuning decision |

This ordering (checkpoint chosen on val → threshold chosen on val → *then* both applied to
test) is what keeps the test numbers honest — every decision that could overfit to a specific
threshold or epoch is made on val, and test only ever sees the final, already-frozen model +
threshold.

## 5. Baselines (context for reading PR-AUC, not part of the optimization loop)

Two reference points, computed once per test set, reported alongside every trained model but
never optimized:
- **Majority-class baseline** — always predicts the more common label. Its PR-AUC equals the
  positive rate of the split by construction (a constant predictor's average precision is just
  the base rate).
- **Position-only leakage probe** — a logistic regression trained on **turn counts only**
  (`[ASST]`/`[USR]` marker counts in `input_text`, deliberately excluding token length, which is
  legitimate story signal, not a construction artifact). This is the *positional-shortcut
  ceiling*: if a trained ModernBERT can't clear this, it's learning to count turns, not to
  detect ambiguity. See `experiment_ledger.md` for why prior-turn jitter + a depth-capped hard-negative
  reply were added specifically to break this shortcut during **data construction** (a separate
  concern from anything in this doc — see `data_walkthrough.md`).

## 6. Per-seed reporting (as of Experiment 11)

Every metric in the table above — not just PR-AUC — is now recorded both as **mean ± std over 5
seeds** and as the **full per-seed list**, via a `metric_block()` helper in the results-writing
cell. Seeds vary weight initialization and data ordering only; they do not change the loss,
checkpoint-selection metric, or threshold-tuning objective described above — each seed
independently runs the exact same three-stage procedure (train → select best-PR-AUC checkpoint →
tune F1-optimal threshold on val → report on test).
