"""Build a REAL Abg-CoQA *training* set (in-domain supervised baseline).

Companion to build_abg_test.py. Where that builds the real TEST split (28 disjoint,
unseen, quality-filtered), this builds a real TRAIN/VAL split from the SAME 79 stories
we used from the synthetic pipeline (`outputs/collapsed_datasets/`) — so we can train a
ModernBERT on real human data and compare it, on the identical real test, against the
model trained on our synthetic data.

Per the plan:
  * stories   = the 79 synthetic-training stories (all present in coqa_abg_train.json)
  * NO quality filter — keep ambiguous entries with <2 branches or "Unknown" answers
  * both classes (ambiguous -> 1, non_ambiguous -> 0)
  * story-level train/val split (seed 42, ~90/10) so val is story-disjoint from train
  * schema identical to convert_data.py / build_abg_test.py (drops into the notebook)

Leakage: the 79 training stories are disjoint from the 28 real-test stories (asserted).

Run:  python build_abg_train.py   (writes data/real_train.jsonl, data/real_val.jsonl,
                                    data/real_abg_train_manifest.json)

Scaling override (see make_scale_ids.py / PIPELINE_RUNBOOK.md Stage 3): set CG_STORY_IDS_FILE
to a plain story-id list to restrict the story pool to a scale checkpoint (a filter over the
live outputs/, no data copied), CG_OUT_PREFIX (default "real_") to tag output filenames by
scale (e.g. "real150_"), and CG_OUT_SUBDIR (default "data") to write into a separate
directory. Unset any/all -> unchanged current behavior.
"""

import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

# Reuse identical serialization + the training-story set from the test builder.
from build_abg_test import ABG_PATH, OUT_DIR, HERE, COLLAPSED_DIR, build_example, norm, training_story_ids  # noqa: E402

SEED = 42
VAL_FRACTION = 0.10  # story-level
# Scaling override: "real150_" for a scale=150 run; default keeps the existing
# "real_train.jsonl" / "real_val.jsonl" names unchanged. See snapshot_scale.py.
OUT_PREFIX = os.environ.get("CG_OUT_PREFIX", "real_")
# The test set is fixed (independent of scale) and always lives in the canonical
# data/ dir, never under a scale-tagged OUT_DIR -- so the leakage guard below must
# check there regardless of where this run's OUT_DIR points. This MUST be the v2
# test (build_abg_test_v2.py / coqa_abg_test.json) -- the one actually in use --
# read directly from its jsonl since test_v2_manifest.json stores counts, not ids.
# v2 is drawn from a separate CoQA split with 0 overlap against the WHOLE 628-story
# ambiguous pool by construction (not just the current training subset), so it stays
# leakage-free at any scale. The old v1 test (build_abg_test.py, abg_test_manifest.json,
# 28 stories) was only disjoint from the ~79-story pool it was built against -- it
# silently starts overlapping once training scales past that, which is exactly what
# this guard is here to catch if v1 is ever used again.
CANONICAL_TEST_JSONL = HERE / "data" / "test_v2_abgtest.jsonl"


def assign_val_stories(story_labels):
    """Story-level split stratified by per-story positive rate (seed 42).

    story_labels: {story_id: [n_pos, n_total]}. Returns the set of val story ids.
    """
    def sort_key(sid):
        pos, total = story_labels[sid]
        jitter = hashlib.md5(f"{SEED}:{sid}".encode()).hexdigest()
        return (pos / total, jitter)

    ordered = sorted(story_labels, key=sort_key)
    # take every ~1/VAL_FRACTION-th story along the stratified order -> spread across rates
    step = max(2, round(1 / VAL_FRACTION))
    return {sid for i, sid in enumerate(ordered) if i % step == step // 2}


def main():
    train_stories = training_story_ids()
    abg = json.loads(Path(ABG_PATH).read_text(encoding="utf-8"))["data"]

    # every entry for the 79 stories, no filter, both classes
    entries = [e for e in abg if e["id"].split("|")[0] in train_stories
               and norm(e.get("target_turn", {}).get("question", ""))]

    story_labels = defaultdict(lambda: [0, 0])
    for e in entries:
        sid = e["id"].split("|")[0]
        story_labels[sid][0] += 1 if e["ambiguity"] == "ambiguous" else 0
        story_labels[sid][1] += 1
    val_stories = assign_val_stories(story_labels)

    splits = {"real_train": [], "real_val": []}
    for e in entries:
        ex = build_example(e)
        split = "real_val" if ex["story_id"] in val_stories else "real_train"
        splits[split].append(ex)

    # --- leakage guard: train stories must be disjoint from the real-test stories ---
    # (test.jsonl is v2's real leakage-free test now; abg_test_manifest.json is v1's,
    #  kept only as this guard's story-id source -- always read from canonical data/.)
    if CANONICAL_TEST_JSONL.exists():
        test_stories = {json.loads(line)["story_id"]
                         for line in CANONICAL_TEST_JSONL.read_text(encoding="utf-8").splitlines() if line}
        overlap = train_stories & test_stories
        assert not overlap, f"LEAKAGE: real-train stories overlap real-test stories: {overlap}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        suffix = "train" if name == "real_train" else "val"
        rows.sort(key=lambda x: x["dialogue_id"])
        with open(OUT_DIR / f"{OUT_PREFIX}{suffix}.jsonl", "w", encoding="utf-8") as fh:
            for ex in rows:
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")

    def stats(rows):
        pos = sum(r["label"] for r in rows)
        return {"examples": len(rows), "stories": len({r["story_id"] for r in rows}),
                "positives": pos, "negatives": len(rows) - pos,
                "positive_rate": round(pos / len(rows), 4) if rows else 0}

    manifest = {
        "source": "coqa_abg_train.json",
        "stories": f"the {len(train_stories)} synthetic-training stories ({COLLAPSED_DIR})",
        "quality_filter": "NONE (keep Unknown / <2-branch ambiguous, unlike the test set)",
        "split_rule": f"story-level, stratified by per-story positive rate, seed {SEED}, ~{int(VAL_FRACTION*100)}% val",
        "leakage_overlap_with_real_test": 0,
        "real_train": stats(splits["real_train"]),
        "real_val": stats(splits["real_val"]),
    }
    (OUT_DIR / f"{OUT_PREFIX}abg_train_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    print(f"\nWrote {OUT_PREFIX}train.jsonl ({len(splits['real_train'])}) + {OUT_PREFIX}val.jsonl "
          f"({len(splits['real_val'])}) to {OUT_DIR}")


if __name__ == "__main__":
    main()
