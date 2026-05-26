"""
Batch evaluation runner for the refactored package.

Usage:
  python -m ambiguity_clarification_pipeline.run_evaluation --story-ids 2278,5238,2006
  python -m ambiguity_clarification_pipeline.run_evaluation --story-ids 2278,5238 --mode option_a
  python -m ambiguity_clarification_pipeline.run_evaluation --story-ids 2278,5238 --mode both --quiet
"""

import argparse
import subprocess
import sys


def parse_story_ids(story_ids_str: str) -> list[str]:
    """Parse comma-separated story IDs."""
    return [story_id.strip() for story_id in story_ids_str.split(",") if story_id.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run package evaluation for multiple story IDs.",
    )
    parser.add_argument(
        "--story-ids",
        type=str,
        required=True,
        help="Comma-separated story IDs to evaluate (e.g., 2278,5238,2006)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["option_a", "option_b", "both"],
        default="both",
        help="Evaluation mode: option_a, option_b, or both (default: both)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress detailed child output and print only progress lines.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop immediately if any evaluation fails.",
    )
    args = parser.parse_args()

    story_ids = parse_story_ids(args.story_ids)
    if not story_ids:
        print("ERROR: No valid story IDs provided")
        sys.exit(1)

    modes = ["option_a", "option_b"] if args.mode == "both" else [args.mode]

    print(f"\n{'=' * 70}")
    print("  BATCH EVALUATION")
    print(f"{'=' * 70}")
    print(f"  Story IDs: {', '.join(story_ids)}")
    print(f"  Modes    : {', '.join(modes)}")
    print(f"  Total    : {len(story_ids)} stories x {len(modes)} mode(s) = {len(story_ids) * len(modes)} evaluations")
    print(f"{'=' * 70}\n")

    completed = 0
    skipped = 0
    failed = 0

    for story_id in story_ids:
        for mode in modes:
            eval_name = f"{story_id} ({mode})"
            print(f"[{completed + skipped + failed + 1}] Evaluating story {eval_name}...", end=" ", flush=True)

            cmd = [
                sys.executable,
                "-m",
                "ambiguity_clarification_pipeline.evaluation.evaluate",
                "--storyID",
                story_id,
                "--mode",
                mode,
            ]

            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=300,
                )

                combined_output = f"{result.stdout}\n{result.stderr}"
                if not args.quiet:
                    if result.stdout:
                        print()
                        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
                    if result.stderr:
                        print(result.stderr, end="" if result.stderr.endswith("\n") else "\n", file=sys.stderr)

                if result.returncode == 0:
                    if "SKIPPING Story" in combined_output:
                        print("skipped")
                        skipped += 1
                    else:
                        print("ok")
                        completed += 1
                else:
                    print("failed")
                    failed += 1
                    if args.stop_on_error:
                        print(f"\nStopping due to error in {eval_name}")
                        sys.exit(1)
            except subprocess.TimeoutExpired:
                print("timeout")
                failed += 1
                if args.stop_on_error:
                    print(f"\nStopping due to timeout in {eval_name}")
                    sys.exit(1)
            except Exception as exc:
                print(f"exception: {exc}")
                failed += 1
                if args.stop_on_error:
                    print(f"\nStopping due to exception in {eval_name}")
                    sys.exit(1)

    print(f"\n{'=' * 70}")
    print("  BATCH EVALUATION COMPLETE")
    print(f"{'=' * 70}")
    print(f"  Completed : {completed}")
    print(f"  Skipped   : {skipped}")
    print(f"  Failed    : {failed}")
    print(f"  Total     : {completed + skipped + failed}")
    print(f"{'=' * 70}\n")

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
