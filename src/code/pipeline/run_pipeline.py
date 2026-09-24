#!/usr/bin/env python3
"""
Common runner for the two-stage synthetic-dialogue pipeline: KG extraction (Stage 1,
kg_extraction/run.py) then ambiguity-clarification dialogue generation (Stage 2,
dialogue_generation/run_kg_pipeline_v2.py). Chains the two existing, independently
resumable CLIs via subprocess and wires Stage 1's output KG file straight into Stage 2's
--graph, replacing the manual copy-the-path-between-two-commands step the old
PIPELINE_RUNBOOK.md documented.

Neither stage's own script is modified or refactored here -- both keep their full existing
CLI surface, idempotency, and resumability untouched. Anything this runner doesn't expose
directly can be forwarded verbatim via --stage1-args / --stage2-args.

Usage:
    python src/code/pipeline/run_pipeline.py --stage1-args "--limit 50"
    python src/code/pipeline/run_pipeline.py --story-ids id1,id2 --skip-stage1
    python src/code/pipeline/run_pipeline.py --dry-run --stage1-args "--limit 5"
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent  # src/code/pipeline/
REPO_ROOT = HERE.parents[2]  # climbs code/, src/ -> repo root
KG_EXTRACTION_DIR = HERE / "kg_extraction"
DEFAULT_INPUT = REPO_ROOT / "src" / "data" / "interim" / "coqa_abg_ambiguous_stories.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "kg"


def run_step(label, cmd, cwd, dry_run):
    print(f"\n=== {label} ===")
    print(" ".join(str(c) for c in cmd))
    if dry_run:
        return
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode != 0:
        print(f"\n{label} failed (exit {result.returncode}) -- stopping.", file=sys.stderr)
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(
        description="Run KG extraction then dialogue generation as one pipeline."
    )
    parser.add_argument(
        "--input", default=str(DEFAULT_INPUT),
        help="Stage 1's stories file (default: src/data/interim/coqa_abg_ambiguous_stories.json)",
    )
    parser.add_argument(
        "--output-dir", default=str(DEFAULT_OUTPUT_DIR),
        help="Stage 1's KG output dir -- Stage 2 reads its --graph from here too",
    )
    parser.add_argument(
        "--story-ids", default=None,
        help="Comma-separated story IDs for Stage 2 (default: every story in the graph)",
    )
    parser.add_argument("--skip-stage1", action="store_true")
    parser.add_argument("--skip-stage2", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print both commands, run neither.")
    parser.add_argument(
        "--stage1-args", default="",
        help='Extra args forwarded verbatim to run.py, e.g. "--limit 50 --model qwen/qwen3.7-max"',
    )
    parser.add_argument(
        "--stage2-args", default="",
        help='Extra args forwarded verbatim to run_kg_pipeline_v2.py, e.g. "--prior-turns 2"',
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    graph_path = output_dir / "coqa_abg_kg.json"

    if not args.skip_stage1:
        cmd1 = [
            sys.executable, str(KG_EXTRACTION_DIR / "run.py"),
            "--input", args.input,
            "--output-dir", str(output_dir),
        ] + shlex.split(args.stage1_args)
        run_step("Stage 1 -- KG extraction (run.py)", cmd1, cwd=None, dry_run=args.dry_run)

    if not args.skip_stage2:
        cmd2 = [
            sys.executable, "-m", "dialogue_generation.run_kg_pipeline_v2",
            "--graph", str(graph_path),
        ]
        if args.story_ids:
            cmd2 += ["--story-ids", args.story_ids]
        cmd2 += shlex.split(args.stage2_args)
        # cwd=HERE (src/code/pipeline/) so "dialogue_generation" resolves as a top-level
        # package for -m, and its internal relative imports (from .config import, etc.)
        # resolve correctly.
        run_step(
            "Stage 2 -- dialogue generation (run_kg_pipeline_v2.py)",
            cmd2, cwd=str(HERE), dry_run=args.dry_run,
        )

    if not args.dry_run:
        print("\nDone.")


if __name__ == "__main__":
    main()
