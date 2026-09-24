"""Slice the master attempted-story order to N ids, for a scale checkpoint.

No data is copied or snapshotted. outputs/collapsed_datasets/ is a single, live,
append-only directory (one collapsed_dataset_<story_id>.json per story, never pruned
or rewritten) -- Stage-1's "--limit N" already IS the checkpoint boundary, applied to
the same master ordered list. So "the state at N attempted stories" is fully
reconstructible at any later time, from any later (larger) outputs/, by filtering to
just the first N ids of that list. There is nothing to snapshot.

Run (from Evaluation/Phase 2/ambiguity_detection/, any tree):
  python make_scale_ids.py --tag 200 --limit 200

Writes: scale_ids/<tag>.txt (plain story ids, one per line -- tiny, committed)
Then (pass CG_OUTPUTS_DIR too if the freshest outputs/ lives in a different tree, e.g. the
main KG_Gen tree, rather than this one's local copy -- read directly, nothing copied):
  CG_STORY_IDS_FILE="scale_ids/<tag>.txt" CG_OUT_PREFIX="syn<tag>_"  CG_OUT_SUBDIR="data_scaling" [CG_OUTPUTS_DIR=...] python convert_data.py
  CG_STORY_IDS_FILE="scale_ids/<tag>.txt" CG_OUT_PREFIX="real<tag>_" CG_OUT_SUBDIR="data_scaling" [CG_OUTPUTS_DIR=...] python build_abg_train.py
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[4]
# The master ordered list Stage 1 slices via --limit (see PIPELINE_RUNBOOK.md Stage 1),
# authored on KG_Gen at pre_preparation/story_ids_batch_combined_no.txt. Evaluation keeps
# its OWN committed copy (same convention build_abg_test.py already uses for the same
# file) so this script never depends on cross-branch git history at runtime -- that copy
# must be manually re-synced whenever KG_Gen's list grows (see PIPELINE_RUNBOOK.md Stage
# 0.4). Only falls back to `git show KG_Gen:...` if the committed copy is ever missing.
DEFAULT_MASTER = REPO_ROOT / "src" / "code" / "evaluation" / "Phase 1" / "Labelling Setup" / "story_ids_batch_combined_no.txt"
# Sanity-check source: outputs/ is untracked on every branch, so it persists across checkouts
# in this same consolidated tree regardless of which branch (KG_Gen/Evaluation) is active.
# Override with --outputs-dir or CG_OUTPUTS_DIR if it ever lives somewhere else again.
DEFAULT_OUTPUTS = REPO_ROOT / "outputs"
IDS_DIR = HERE / "scale_ids"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help='scale label, e.g. "200" (== --limit, by convention)')
    ap.add_argument("--limit", type=int, required=True, help="how many ids to take from the master list")
    ap.add_argument("--master", default=str(DEFAULT_MASTER), help=f"master ordered id list (default: {DEFAULT_MASTER})")
    ap.add_argument("--outputs-dir", default=os.environ.get("CG_OUTPUTS_DIR", str(DEFAULT_OUTPUTS)),
                     help=f"outputs/ root to sanity-check against, read-only (default: {DEFAULT_OUTPUTS})")
    args = ap.parse_args()
    live_collapsed_dir = Path(args.outputs_dir) / "collapsed_datasets"

    master = Path(args.master)
    if master.exists():
        master_text = master.read_text(encoding="utf-8")
    else:
        # Fall back to reading it out of KG_Gen's git history (see the DEFAULT_MASTER comment).
        result = subprocess.run(
            ["git", "show", "KG_Gen:pre_preparation/story_ids_batch_combined_no.txt"],
            capture_output=True, text=True, cwd=REPO_ROOT,
        )
        if result.returncode != 0 or not result.stdout.strip():
            sys.exit(f"ERROR: {master} does not exist, and `git show KG_Gen:pre_preparation/"
                      f"story_ids_batch_combined_no.txt` failed too. Pass --master explicitly.\n{result.stderr}")
        master_text = result.stdout
        print(f"({master} not present -- read from KG_Gen's git history instead)")
    all_ids = [ln.strip() for ln in master_text.splitlines() if ln.strip()]
    if args.limit > len(all_ids):
        sys.exit(f"ERROR: --limit {args.limit} exceeds the master list's {len(all_ids)} ids.")
    selected = all_ids[: args.limit]

    IDS_DIR.mkdir(parents=True, exist_ok=True)
    out = IDS_DIR / f"{args.tag}.txt"
    out.write_text("\n".join(selected) + "\n", encoding="utf-8")

    # Sanity check against whatever's currently in the LIVE outputs/ -- no copy, just a read.
    selected_set = set(selected)
    n_attempted_present = n_working = n_relations = 0
    if live_collapsed_dir.is_dir():
        for f in live_collapsed_dir.glob("collapsed_dataset_*.json"):
            sid = f.stem[len("collapsed_dataset_"):]
            if sid not in selected_set:
                continue
            n_attempted_present += 1
            records = json.loads(f.read_text(encoding="utf-8"))
            if records:
                n_working += 1
                n_relations += len(records)

    print(f"Wrote {len(selected)} ids to {out}")
    print(f"outputs/ checked: {args.outputs_dir}")
    print(f"  -> {n_attempted_present}/{len(selected)} of these ids extracted, "
          f"{n_working} working (non-empty), {n_relations} relations.")
    if n_attempted_present < len(selected):
        print("NOTE: some ids in this slice aren't in the checked outputs/ yet -- either Stage 1/2 hasn't "
              "reached them, or you need --outputs-dir/CG_OUTPUTS_DIR pointing at the tree that does have "
              "them (e.g. the main KG_Gen tree). The filter below just skips missing files, no error.")
    outputs_env = "" if args.outputs_dir == str(REPO_ROOT / "outputs") else f'CG_OUTPUTS_DIR="{args.outputs_dir}" '
    print(f"\nNext: {outputs_env}CG_STORY_IDS_FILE=\"{out}\" CG_OUT_PREFIX=\"syn{args.tag}_\"  CG_OUT_SUBDIR=\"data_scaling\" python convert_data.py")
    print(f"      {outputs_env}CG_STORY_IDS_FILE=\"{out}\" CG_OUT_PREFIX=\"real{args.tag}_\" CG_OUT_SUBDIR=\"data_scaling\" python build_abg_train.py")


if __name__ == "__main__":
    main()
