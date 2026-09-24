"""Build the REAL, quality-filtered Abg-CoQA test set into data/test.jsonl.

Training uses our synthetic pipeline data (convert_data.py -> train/val); the *test*
split is real human-annotated Abg-CoQA turns, so we measure whether synthetic training
transfers to real ambiguity detection.

Source: coqa_abg_train.json (each entry = one per-turn example with a human `ambiguity`
label). We keep only stories in the `story_ids_batch_combined_no.txt` index that are NOT
in our training story pool (leakage-free), take the first N_TEST_STORIES in file order,
and apply a quality filter.

Quality filter (drop the WHOLE entry, per the plan):
  * ambiguous entry with <2 clarification branches  -> not actually ambiguous
  * ambiguous entry with any "Unknown" org_ans/clr_ans -> degenerate answer
  * any entry missing a target-turn question         -> malformed
Non-ambiguous entries (empty clarification_turn) are kept as-is (negatives).

Output schema matches convert_data.py exactly, so the Kaggle notebook consumes it
unchanged:  dialogue_id, story_id, turn_index, label, input_text, target_only_text,
target_text.

Run:  python build_abg_test.py   (writes data/test.jsonl + data/abg_test_manifest.json)
"""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

# Reuse the identical serialization + scale filter used for the synthetic training
# data. convert_data reads the same CG_STORY_IDS_FILE / CG_OUT_SUBDIR env vars, so
# this import stays in sync automatically for scale runs (see make_scale_ids.py).
from convert_data import CTX, USR, OUT_DIR, STORIES_DIR, COLLAPSED_DIR, STORY_ID_FILTER, serialize  # noqa: E402

N_TEST_STORIES = 28

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[4]
ABG_PATH = REPO_ROOT / "src" / "data" / "external" / "coqa_abg_train.json"
COMBINED_FILE = REPO_ROOT / "src" / "code" / "evaluation" / "Phase 1" / "Labelling Setup" / "story_ids_batch_combined_no.txt"


def load_combined_ids():
    """Story-ID filter, in file order. Prefer the working tree; fall back to KG_Gen."""
    if COMBINED_FILE.exists():
        text = COMBINED_FILE.read_text(encoding="utf-8")
    else:
        text = subprocess.run(
            ["git", "show", "KG_Gen:pre_preparation/story_ids_batch_combined_no.txt"],
            capture_output=True, text=True, cwd=REPO_ROOT,
        ).stdout
    return [ln.strip() for ln in text.split() if ln.strip()]


def training_story_ids():
    ids = set()
    for f in COLLAPSED_DIR.glob("collapsed_dataset_*.json"):
        if STORY_ID_FILTER is not None and f.stem[len("collapsed_dataset_"):] not in STORY_ID_FILTER:
            continue
        for r in json.loads(f.read_text(encoding="utf-8")):
            ids.add(r["story_id"])
    return ids


def norm(text):
    return " ".join(str(text).split())


def degenerate_reason(entry):
    """Return a drop-reason for an ambiguous entry, or None if it is clean."""
    answers = entry.get("clarification_turn", {}).get("answers", [])
    if len(answers) < 2:
        return "single_branch"
    for a in answers:
        for key in ("org_ans", "clr_ans"):
            if str(a.get(key, "")).strip().lower() == "unknown":
                return "unknown_answer"
    return None


def build_example(entry):
    story_text = norm(entry["story"])
    turns = []
    for h in sorted(entry.get("history_turns", []), key=lambda t: t.get("turn_id", 0)):
        turns.append(("user", norm(h.get("question", "")), None))
        turns.append(("assistant", norm(h.get("answer", "")), None))
    target_q = norm(entry["target_turn"].get("question", ""))
    turns.append(("user", target_q, None))  # target turn last; classified
    return {
        "dialogue_id": entry["id"],
        "story_id": entry["id"].split("|")[0],
        "turn_index": entry["target_turn"].get("turn_id"),
        "label": 1 if entry["ambiguity"] == "ambiguous" else 0,
        "input_text": serialize(story_text, turns),
        "target_only_text": f"{CTX} {story_text}\n{USR} {target_q}",
        "target_text": target_q,
    }


def main():
    combined = load_combined_ids()
    train_ids = training_story_ids()
    disjoint_order = [s for s in combined if s not in train_ids]
    selected = disjoint_order[:N_TEST_STORIES]
    selected_set = set(selected)

    abg = json.loads(ABG_PATH.read_text(encoding="utf-8"))["data"]

    examples = []
    dropped = Counter()
    raw = 0
    for e in abg:
        if e["id"].split("|")[0] not in selected_set:
            continue
        raw += 1
        if not norm(e.get("target_turn", {}).get("question", "")):
            dropped["no_target_question"] += 1
            continue
        if e["ambiguity"] == "ambiguous":
            reason = degenerate_reason(e)
            if reason:
                dropped[reason] += 1
                continue
        examples.append(build_example(e))

    examples.sort(key=lambda x: x["dialogue_id"])

    # --- guards -------------------------------------------------------------
    for ex in examples:
        assert ex["story_id"] in selected_set, f"unexpected story {ex['story_id']}"
        assert ex["story_id"] not in train_ids, f"LEAKAGE: {ex['story_id']} is a training story"
        assert ex["input_text"].startswith(CTX)
        assert ex["label"] in (0, 1)
    assert selected_set.isdisjoint(train_ids), "LEAKAGE: selected test stories overlap training"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "test.jsonl", "w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")

    n_pos = sum(e["label"] for e in examples)
    manifest = {
        "source": "coqa_abg_train.json",
        "filter_index": "story_ids_batch_combined_no.txt (disjoint from training)",
        "n_test_stories_requested": N_TEST_STORIES,
        "selected_story_ids": selected,
        "stories_with_examples": sorted({e["story_id"] for e in examples}),
        "raw_entries": raw,
        "kept": len(examples),
        "dropped_total": sum(dropped.values()),
        "dropped_by_reason": dict(dropped),
        "positives": n_pos,
        "negatives": len(examples) - n_pos,
        "positive_rate": round(n_pos / len(examples), 4) if examples else 0,
        "leakage_overlap_with_training": len(selected_set & train_ids),
        "quality_filter": "drop ambiguous entry if <2 branches or any Unknown org_ans/clr_ans",
    }
    (OUT_DIR / "abg_test_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps({k: v for k, v in manifest.items()
                      if k not in ("selected_story_ids", "stories_with_examples")}, indent=2))
    print(f"\nWrote {len(examples)} test examples to {OUT_DIR / 'test.jsonl'}")


if __name__ == "__main__":
    main()
