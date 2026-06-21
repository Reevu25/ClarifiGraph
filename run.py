"""
CLI entry point for the OIE -> Knowledge Graph pipeline.

Examples
--------
    # Full pipeline on a local stories file (output dir auto-named from model):
    python run.py --input stories.jsonl

    # Pick a model / use its free tier / custom output dir:
    python run.py --input stories.jsonl --model deepseek/deepseek-chat-v3-0324 --free
    python run.py --input stories.jsonl --output-dir my_run

    # Quick smoke-test on the first 2 stories, with HTML graphs:
    python run.py --input stories.jsonl --limit 2 --visualize

    # Toggle stages off:
    python run.py --input stories.jsonl --no-coref --no-relation-canon
    python run.py --input .\coqa_abg_train.json --ids-file .\story_ids_batch_combined_no.txt --model "openrouter/owl-alpha" --output-dir Owl_A --limit 2 --visualize
Input format & credentials: see the "OIE Pipeline (script)" section in README.md.

USE THIS : python run.py --input coqa_abg_ambiguous_stories.json --ids-file .\story_ids_batch_combined_no.txt --model "qwen/qwen3.7-max" --output-dir Abg-CoQA-Final_Qwen_3.7_Max --limit 100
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
        help="Path to stories file (.jsonl / .json / .csv). Each row needs a 'story' field.",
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

        # Save after every story (success or failure)
        save_incremental(output_path, results)

        if args.sleep > 0:
            time.sleep(args.sleep)

    print(f"\n✅ Done. Saved to {output_path}")
    pipeline.close()


if __name__ == "__main__":
    asyncio.run(main())
