"""Freeze a scale checkpoint of outputs/collapsed_datasets/ (+ matching stories/) so
convert_data.py / build_abg_train.py can be pointed at a fixed story count via
CG_SNAPSHOT_DIR, instead of the live, monotonically-growing outputs/ tree.

Why this exists: outputs/collapsed_datasets/ is a single shared directory that keeps
growing as Stage 2 (dialogueGen) processes more stories. To reproduce "the state at
100 attempted stories" after Stage 2 has moved on to 150/200, you need a snapshot taken
AT that checkpoint. Take it right after each Stage-2 batch finishes, before running the
next batch. See PIPELINE_RUNBOOK.md Stage 3.

Run (from Evaluation/Phase 2/ambiguity_detection/, any tree):
  python snapshot_scale.py --tag 200
  python snapshot_scale.py --tag 200 --source "../../../../ClarifiGraph/outputs"

Writes: scaling_snapshots/<tag>/collapsed_datasets/*.json
        scaling_snapshots/<tag>/stories/story_<id>.txt   (only the ones referenced)
Then:
  CG_SNAPSHOT_DIR=".../scaling_snapshots/<tag>" CG_OUT_PREFIX="syn<tag>_" CG_OUT_SUBDIR="data_scaling" python convert_data.py
  CG_SNAPSHOT_DIR=".../scaling_snapshots/<tag>" CG_OUT_PREFIX="real<tag>_" CG_OUT_SUBDIR="data_scaling" python build_abg_train.py
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DEFAULT_SOURCE = REPO_ROOT.parent / "ClarifiGraph" / "outputs"  # the KG_Gen tree, where Stage 2 runs
SNAPSHOTS_DIR = HERE / "scaling_snapshots"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help='scale label, e.g. "200" (attempted-story count)')
    ap.add_argument("--source", default=str(DEFAULT_SOURCE),
                     help=f"outputs/ dir to snapshot FROM (default: {DEFAULT_SOURCE})")
    ap.add_argument("--expect-stories", type=int, default=None,
                     help="sanity check: fail if the snapshotted story count differs")
    args = ap.parse_args()

    src = Path(args.source)
    src_collapsed = src / "collapsed_datasets"
    src_stories = src / "stories"
    if not src_collapsed.is_dir():
        sys.exit(f"ERROR: {src_collapsed} does not exist. Pass --source pointing at an outputs/ dir.")

    dst = SNAPSHOTS_DIR / args.tag
    dst_collapsed = dst / "collapsed_datasets"
    dst_stories = dst / "stories"
    if dst.exists():
        sys.exit(f"ERROR: {dst} already exists. Pick a new --tag or delete it first (snapshots are immutable).")
    dst_collapsed.mkdir(parents=True)
    dst_stories.mkdir(parents=True)

    story_ids = set()
    n_files = n_relations = n_empty = 0
    for f in sorted(src_collapsed.glob("collapsed_dataset_*.json")):
        shutil.copy2(f, dst_collapsed / f.name)
        n_files += 1
        records = json.loads(f.read_text(encoding="utf-8"))
        if not records:
            n_empty += 1
            continue
        for r in records:
            story_ids.add(r["story_id"])
            n_relations += 1

    n_stories_missing_text = 0
    for sid in sorted(story_ids):
        p = src_stories / f"story_{sid}.txt"
        if p.exists():
            shutil.copy2(p, dst_stories / p.name)
        else:
            n_stories_missing_text += 1

    manifest = {
        "tag": args.tag,
        "source": str(src),
        "collapsed_files": n_files,
        "empty_collapsed_files": n_empty,
        "stories_with_ambiguity": len(story_ids),
        "relations": n_relations,
        "stories_missing_text": n_stories_missing_text,
    }
    (dst / "snapshot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))

    if args.expect_stories is not None and len(story_ids) != args.expect_stories:
        sys.exit(f"\nWARNING: expected {args.expect_stories} stories, got {len(story_ids)} "
                  f"(snapshot was still written to {dst} -- delete it if this is wrong).")

    print(f"\nSnapshot written to {dst}")
    print(f"Next: CG_SNAPSHOT_DIR=\"{dst}\" CG_OUT_PREFIX=\"syn{args.tag}_\" CG_OUT_SUBDIR=\"data_scaling\" python convert_data.py")
    print(f"      CG_SNAPSHOT_DIR=\"{dst}\" CG_OUT_PREFIX=\"real{args.tag}_\" CG_OUT_SUBDIR=\"data_scaling\" python build_abg_train.py")


if __name__ == "__main__":
    main()
