"""
CLI entry point for the OIE -> Knowledge Graph pipeline.

Examples (from the repo root)
--------
    # Quick smoke-test on the example stories, with HTML graphs:
    python src/kg_extraction/run.py --input data/example_stories.json --limit 2 --visualize

    # Pick a model / use its free tier / custom output dir:
    python src/kg_extraction/run.py --input data/example_stories.json --model deepseek/deepseek-chat-v3-0324 --free
    python src/kg_extraction/run.py --input data/example_stories.json --output-dir outputs/kg

    # Only the curated stories:
    python src/kg_extraction/run.py --input data/dataset-prep/dataset-builder/coqa_abg_ambiguous_stories.json --ids-file data/dataset-prep/non-temporal_curation/kept_ids.txt --model qwen/qwen3.7-max --output-dir outputs/kg

    # Toggle steps off:
    python src/kg_extraction/run.py --input data/example_stories.json --no-coref --no-relation-canon

Input format, credentials and every flag: docs/kg_extraction.md.
"""

import argparse
import asyncio
import os
import re
import sys
import time

# Print emoji/Unicode logs safely on Windows consoles.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from tqdm import tqdm

from oie_pipeline import config
from oie_pipeline.pipeline import CoQAHybridPipeline
from oie_pipeline.io_utils import (
    load_stories,
    select_stories,
    load_existing,
    save_incremental,
)


def _sanitize_model(model_name: str) -> str:
    """qwen/qwen3.7-max -> qwen3.7-max  (for use in a folder name)."""
    name = model_name.split("/")[-1]
    name = name.replace(":free", "")
    name = re.sub(r"[^A-Za-z0-9.\-]+", "_", name)
    return name.strip("_") or "model"


def parse_args():
    p = argparse.ArgumentParser(description="OIE -> Knowledge Graph pipeline")
    p.add_argument(
        "--input",
        required=True,
        help="Path to stories file (.jsonl / .json / .csv). Each row needs story text (story, text, passage or context) and should have an id (id, story_id or _id).",
    )
    p.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Default: 'Abg-CoQA-<model>'.",
    )
    p.add_argument(
        "--model",
        default=config.MODEL,
        help=f"OpenRouter model id (default: {config.MODEL}).",
    )
    p.add_argument(
        "--free",
        action="store_true",
        help="Use the model's free tier (appends ':free').",
    )
    p.add_argument(
        "--ids-file",
        default=None,
        help="Text file with one story id per line. If present, process exactly "
        "those ids (capped by --limit). If absent/missing, fall back to random "
        "sampling of --limit stories.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max stories to process. With --ids-file: caps the matched ids. "
        "Without it: random-sample this many (or use all if limit >= dataset size).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling when no --ids-file is used. Default: 42.",
    )
    p.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Seconds to pause between stories (rate-limit cooldown). Default: 0.",
    )
    p.add_argument(
        "--no-coref", action="store_true", help="Skip coreference resolution."
    )
    p.add_argument(
        "--no-entity-resolution", action="store_true", help="Skip entity resolution."
    )
    p.add_argument(
        "--no-relation-canon",
        action="store_true",
        help="Skip relation canonicalization.",
    )
    p.add_argument(
        "--visualize", action="store_true", help="Save an HTML graph per story."
    )
    return p.parse_args()


async def main():
    args = parse_args()
    config.validate()

    free = args.free or config.FREE
    output_dir = args.output_dir or ("Abg-CoQA-" + _sanitize_model(args.model))
    output_path = os.path.join(output_dir, "coqa_abg_kg.json")

    # Load input, pick which stories to process, then load resume state
    stories = load_stories(args.input)
    stories = select_stories(
        stories, ids_file=args.ids_file, limit=args.limit, seed=args.seed
    )
    results = load_existing(output_path)

    if args.visualize:
        from oie_pipeline.visualize import save_kg_html

    pipeline = CoQAHybridPipeline(
        config.NEO4J_URI,
        config.NEO4J_USERNAME,
        config.NEO4J_PASSWORD,
        model_name=args.model,
        free=free,
    )

    print(f"🧠 Model: {pipeline.llm.model_name}  |  📂 Output: {output_path}")

    if not pipeline.verify_connection():
        pipeline.close()
        sys.exit(1)

    print("\n🚀 Starting batch processing...")
    failed = []
    for item in tqdm(stories, desc="Processing Stories"):
        story_id = item["id"]
        if story_id in results:
            continue

        try:
            adj_list = await pipeline.process_story(
                item["story"],
                run_coref=not args.no_coref,
                run_entity_resolution=not args.no_entity_resolution,
                run_relation_canonicalization=not args.no_relation_canon,
            )
            results[story_id] = adj_list
            if args.visualize and adj_list:
                save_kg_html(adj_list, story_id=story_id, output_dir=output_dir)
        except Exception as e:
            tqdm.write(f"❌ Error on {story_id}: {e}")
            results[story_id] = {"error": str(e)}
            failed.append(story_id)

        # Save after every story (success or failure)
        save_incremental(output_path, results)

        if args.sleep > 0:
            time.sleep(args.sleep)

    if failed:
        print(f"\n⚠️ {len(failed)} story(ies) failed in this run: {failed}")
        print("   Saved as errors. Re-running the same command retries them; Stage 2 skips them.")
    print(f"\n✅ Done. Saved to {output_path}")
    pipeline.close()


if __name__ == "__main__":
    asyncio.run(main())
