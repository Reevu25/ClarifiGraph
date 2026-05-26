"""
LLM pipeline orchestrator — Option A and Option B baselines.

Option A : LLM given pipeline relation names (generate_model_response.generate_ambiguity_tree)
Option B : LLM discovers relations independently (generate_direct_llm_response.generate_ambiguity_tree_direct)

Both options use GROQ models accessed via the OpenAI-compatible API.

Usage (as module):
  python -m ambiguity_clarification_pipeline.run_llm_pipeline --story-ids 5238
  python -m ambiguity_clarification_pipeline.run_llm_pipeline --story-ids 5238,2006
  python -m ambiguity_clarification_pipeline.run_llm_pipeline --story-ids 5238 --skip-option-b
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from .config import (
    DEFAULT_COQA_PATH,
    ALGO_TREE_DIR,
    LLM_TREES_DIR,
    LLM_VIZ_DIR,
    LLM_DIRECT_TREES_DIR,
    LLM_DIRECT_VIZ_DIR,
    LLM_ONLY_LOGS_DIR,
    ensure_output_dirs,
)
from .shared.env_utils import resolve_groq_api_keys, resolve_groq_model_candidates
from .shared.json_utils import load_json, save_json
from .shared.tree_visualization import write_visualization

import ambiguity_clarification_pipeline.llm_pipeline.option_a.generate_model_response as option_a_mod
import ambiguity_clarification_pipeline.llm_pipeline.option_b.generate_direct_llm_response as option_b_mod


# ── Skip-check helpers ────────────────────────────────────────────────────────

def _is_valid_json(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with path.open("r", encoding="utf-8") as f:
            json.load(f)
        return True
    except Exception:
        return False


def _load_json_or_none(path: Path) -> Optional[Any]:
    if not _is_valid_json(path):
        return None
    try:
        return load_json(path)
    except Exception:
        return None


def _is_nonempty_text(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        return bool(path.read_text(encoding="utf-8", errors="ignore").strip())
    except Exception:
        return False


def _get_story_relation_map(data: Any, story_id: str) -> Optional[Dict[str, Any]]:
    if not isinstance(data, dict) or story_id not in data or not isinstance(data[story_id], dict):
        return None
    return data[story_id]


def _is_string_pair_list(value: Any) -> bool:
    if not isinstance(value, list) or len(value) == 0:
        return False
    for item in value:
        if not (
            isinstance(item, list)
            and len(item) >= 2
            and isinstance(item[0], str)
            and isinstance(item[1], str)
        ):
            return False
    return True


def _is_valid_conv_like_node(node: Any) -> bool:
    if not isinstance(node, dict) or not isinstance(node.get("ambiguous"), bool):
        return False

    if node["ambiguous"]:
        if not _is_string_pair_list(node.get("clarification_options")):
            return False
        user_map = node.get("user")
        if not isinstance(user_map, dict) or len(user_map) == 0:
            return False
        return all(_is_valid_conv_like_node(child) for child in user_map.values())

    return _is_string_pair_list(node.get("FinalAnswer"))


def _text_contains_all_relations(path: Path, relation_names: set[str]) -> bool:
    if not _is_nonempty_text(path):
        return False
    if not relation_names:
        return True
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return False
    return all(relation_name in text for relation_name in relation_names)


def _option_output_done(
    story_id: str,
    json_path: Path,
    visualization_path: Path,
    required_relations: Optional[set[str]] = None,
) -> bool:
    tree = _load_json_or_none(json_path)
    relation_map = _get_story_relation_map(tree, story_id)
    if relation_map is None:
        return False

    relation_names = set(relation_map.keys())
    if required_relations is not None and relation_names != required_relations:
        return False
    if not all(_is_valid_conv_like_node(node) for node in relation_map.values()):
        return False
    return _text_contains_all_relations(visualization_path, relation_names)


def _option_a_done(story_id: str) -> bool:
    algo_tree = _load_json_or_none(ALGO_TREE_DIR / f"algo_ambiguity_tree_{story_id}.json")
    algo_relation_map = _get_story_relation_map(algo_tree, story_id)
    if algo_relation_map is None:
        return False
    return _option_output_done(
        story_id=story_id,
        json_path=LLM_TREES_DIR / f"conversational_dataset_ambiguity_tree_{story_id}_llm.json",
        visualization_path=LLM_VIZ_DIR / f"conversational_dataset_tree_visualization_{story_id}_llm.txt",
        required_relations=set(algo_relation_map.keys()),
    )


def _option_b_done(story_id: str) -> bool:
    return _option_output_done(
        story_id=story_id,
        json_path=LLM_DIRECT_TREES_DIR / f"conversational_dataset_ambiguity_tree_{story_id}_llm_direct.json",
        visualization_path=LLM_DIRECT_VIZ_DIR / f"conversational_dataset_tree_visualization_{story_id}_llm_direct.txt",
    )


def _option_a_output_paths(story_id: str, run_output_root: Path) -> tuple[Path, Path]:
    return (
        run_output_root / "option_a" / f"conversational_dataset_ambiguity_tree_{story_id}_llm.json",
        run_output_root / "option_a" / f"conversational_dataset_tree_visualization_{story_id}_llm.txt",
    )


def _option_b_output_paths(story_id: str, run_output_root: Path) -> tuple[Path, Path]:
    return (
        run_output_root / "option_b" / f"conversational_dataset_ambiguity_tree_{story_id}_llm_direct.json",
        run_output_root / "option_b" / f"conversational_dataset_tree_visualization_{story_id}_llm_direct.txt",
    )


# ── Per-option runners ────────────────────────────────────────────────────────

def run_option_a(
    story_id: str,
    coqa_path: Path,
    model_name: Optional[str],
    output_path: Optional[Path],
    visualization_path: Optional[Path],
    log,
) -> bool:
    """Generate ambiguity tree with LLM using pipeline-provided relation names."""
    log(f"    Running Option A for story {story_id}")
    try:
        # Load story text
        coqa_data = load_json(coqa_path)
        entries = coqa_data.get("data", [])
        index = int(story_id)
        story_text = entries[index]["story"]

        # Load golden truth (algo tree) — Option A needs the relation names
        golden_truth_path = ALGO_TREE_DIR / f"algo_ambiguity_tree_{story_id}.json"
        if not golden_truth_path.exists():
            log(f"    [FAIL] Option A: algo tree not found at {golden_truth_path}")
            log(f"           Run the KG pipeline (Step 1) first to generate algo trees.")
            return False

        golden_truth = load_json(golden_truth_path)

        # Generate the tree
        output = option_a_mod.generate_ambiguity_tree(
            story_id=story_id,
            story_text=story_text,
            golden_truth=golden_truth,
            model_name=model_name,
        )

        # Save outputs
        out_json = output_path or (LLM_TREES_DIR / f"conversational_dataset_ambiguity_tree_{story_id}_llm.json")
        out_viz = visualization_path or (LLM_VIZ_DIR / f"conversational_dataset_tree_visualization_{story_id}_llm.txt")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_viz.parent.mkdir(parents=True, exist_ok=True)

        with out_json.open("w", encoding="utf-8") as f:
            json.dump(output, f, indent=4, ensure_ascii=False)
        write_visualization(output, out_viz)

        relation_count = len(output.get(story_id, {}))
        log(f"    [OK] Option A done — {relation_count} relation(s)")
        return True
    except Exception as exc:
        log(f"    [FAIL] Option A failed: {exc}")
        return False


def run_option_b(
    story_id: str,
    coqa_path: Path,
    model_name: Optional[str],
    output_path: Optional[Path],
    visualization_path: Optional[Path],
    log,
) -> bool:
    """Generate ambiguity tree with LLM discovering relations independently."""
    log(f"    Running Option B for story {story_id}")
    try:
        # Load story text
        coqa_data = load_json(coqa_path)
        entries = coqa_data.get("data", [])
        index = int(story_id)
        story_text = entries[index]["story"]

        # Generate the tree (no golden truth needed)
        output = option_b_mod.generate_ambiguity_tree_direct(
            story_id=story_id,
            story_text=story_text,
            model_name=model_name,
        )

        # Save outputs
        out_json = output_path or (LLM_DIRECT_TREES_DIR / f"conversational_dataset_ambiguity_tree_{story_id}_llm_direct.json")
        out_viz = visualization_path or (LLM_DIRECT_VIZ_DIR / f"conversational_dataset_tree_visualization_{story_id}_llm_direct.txt")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_viz.parent.mkdir(parents=True, exist_ok=True)

        with out_json.open("w", encoding="utf-8") as f:
            json.dump(output, f, indent=4, ensure_ascii=False)
        write_visualization(output, out_viz)

        discovered_count = len(output.get(story_id, {}))
        log(f"    [OK] Option B done — {discovered_count} relation(s) discovered")
        return True
    except Exception as exc:
        log(f"    [FAIL] Option B failed: {exc}")
        return False


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LLM baselines: Option A (given relations) and Option B (discovers relations)."
    )
    parser.add_argument("--story-ids", type=str, required=True, help="Comma-separated story IDs (e.g. 5238,2006)")
    parser.add_argument("--coqa-path", type=Path, default=DEFAULT_COQA_PATH)
    parser.add_argument("--groq-api-key", type=str, default=None, help="GROQ API key")
    parser.add_argument("--dotenv-path", type=str, default=None, help="Path to .env file")
    parser.add_argument("--model", type=str, default=None, help="Optional LLM model name override")
    parser.add_argument("--skip-option-a", action="store_true", help="Skip Option A")
    parser.add_argument("--skip-option-b", action="store_true", help="Skip Option B")
    parser.add_argument("--quiet-children", action="store_true", help="Suppress detailed Option A/B child logs")
    parser.add_argument(
        "--temp-output",
        action="store_true",
        help="Use temp output folders under outputs/llm_only_temp_runs/<timestamp>/ instead of standard output folders.",
    )
    parser.add_argument(
        "--temp-output-root",
        type=Path,
        default=None,
        help="Optional explicit temp output root. Only used with --temp-output.",
    )
    args = parser.parse_args()

    if args.skip_option_a and args.skip_option_b:
        print("ERROR: Both --skip-option-a and --skip-option-b are set — nothing to run.")
        sys.exit(1)

    ensure_output_dirs()
    LLM_ONLY_LOGS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LLM_ONLY_LOGS_DIR / f"llm_pipeline_{timestamp}.txt"
    summary_path = LLM_ONLY_LOGS_DIR / f"llm_pipeline_summary_{timestamp}.json"
    log_file = open(log_path, "w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    story_ids = [s.strip() for s in args.story_ids.split(",") if s.strip()]
    if not story_ids:
        print("ERROR: No valid story IDs provided in --story-ids.")
        sys.exit(1)

    use_temp_output = args.temp_output
    run_output_root: Optional[Path] = None
    if use_temp_output:
        run_output_root = args.temp_output_root or (LLM_ONLY_LOGS_DIR.parent / "llm_only_temp_runs" / f"run_{timestamp}")
        (run_output_root / "option_a").mkdir(parents=True, exist_ok=True)
        (run_output_root / "option_b").mkdir(parents=True, exist_ok=True)

    log("=" * 70)
    log("  LLM PIPELINE STARTED")
    log(f"  Time      : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  Story IDs : {story_ids}")
    log(f"  Log       : {log_path}")
    if use_temp_output:
        log(f"  Output    : temp folder ({run_output_root})")
    log("=" * 70)

    # Resolve GROQ credentials and configure clients
    log("\n[Setup] Resolving GROQ API key(s)")
    api_keys = resolve_groq_api_keys(
        groq_api_key=args.groq_api_key,
        dotenv_path=args.dotenv_path,
    )
    model_candidates = resolve_groq_model_candidates(args.model, dotenv_path=args.dotenv_path)
    model_name = model_candidates[0]
    log(f"[Setup] API keys configured: {len(api_keys)}")
    log(f"[Setup] Model candidates   : {model_candidates}")

    # Initialize the GROQ client in both modules (shared credentials)
    option_a_mod.set_verbose(not args.quiet_children)
    option_b_mod.set_verbose(not args.quiet_children)
    option_a_mod.init_client(api_keys, model_candidates)
    option_b_mod.init_client(api_keys, model_candidates)

    summary: Dict[str, Any] = {}
    pipeline_start = time.time()

    for idx, story_id in enumerate(story_ids, start=1):
        story_start = time.time()
        log("\n" + "-" * 70)
        log(f"  STORY {idx}/{len(story_ids)}  ->  ID: {story_id}")
        log("-" * 70)

        story_result: Dict[str, Any] = {"story_id": story_id, "steps": {}, "success": True}
        option_a_json_out: Optional[Path] = None
        option_a_viz_out: Optional[Path] = None
        option_b_json_out: Optional[Path] = None
        option_b_viz_out: Optional[Path] = None

        if use_temp_output and run_output_root is not None:
            option_a_json_out, option_a_viz_out = _option_a_output_paths(story_id, run_output_root)
            option_b_json_out, option_b_viz_out = _option_b_output_paths(story_id, run_output_root)

        # ── Option A ──────────────────────────────────────────────────────────
        if not args.skip_option_a:
            algo_tree = _load_json_or_none(ALGO_TREE_DIR / f"algo_ambiguity_tree_{story_id}.json")
            algo_relation_map = _get_story_relation_map(algo_tree, story_id)
            option_a_exists = (
                _option_output_done(
                    story_id,
                    option_a_json_out,
                    option_a_viz_out,
                    required_relations=set(algo_relation_map.keys()) if algo_relation_map is not None else None,
                )
                if use_temp_output and option_a_json_out is not None and option_a_viz_out is not None
                else _option_a_done(story_id)
            )
            if option_a_exists:
                log(f"\n  [A] SKIPPED (Option A output already exists for story {story_id})")
                story_result["steps"]["option_a"] = "skipped-existing"
            else:
                log(f"\n  [A] Option A for story {story_id}")
                ok = run_option_a(
                    story_id=story_id,
                    coqa_path=args.coqa_path,
                    model_name=model_name,
                    output_path=option_a_json_out,
                    visualization_path=option_a_viz_out,
                    log=log,
                )
                story_result["steps"]["option_a"] = "ok" if ok else "failed"
                if not ok:
                    story_result["success"] = False
        else:
            log(f"\n  [A] SKIPPED (--skip-option-a set)")
            story_result["steps"]["option_a"] = "skipped"

        # ── Option B ──────────────────────────────────────────────────────────
        if not args.skip_option_b:
            option_b_exists = (
                _option_output_done(story_id, option_b_json_out, option_b_viz_out)
                if use_temp_output and option_b_json_out is not None and option_b_viz_out is not None
                else _option_b_done(story_id)
            )
            if option_b_exists:
                log(f"\n  [B] SKIPPED (Option B output already exists for story {story_id})")
                story_result["steps"]["option_b"] = "skipped-existing"
            else:
                log(f"\n  [B] Option B for story {story_id}")
                ok = run_option_b(
                    story_id=story_id,
                    coqa_path=args.coqa_path,
                    model_name=model_name,
                    output_path=option_b_json_out,
                    visualization_path=option_b_viz_out,
                    log=log,
                )
                story_result["steps"]["option_b"] = "ok" if ok else "failed"
                if not ok:
                    story_result["success"] = False
        else:
            log(f"\n  [B] SKIPPED (--skip-option-b set)")
            story_result["steps"]["option_b"] = "skipped"

        if use_temp_output and option_a_json_out is not None and option_a_viz_out is not None:
            story_result["steps"]["option_a_output_json"] = str(option_a_json_out)
            story_result["steps"]["option_a_output_viz"] = str(option_a_viz_out)
        if use_temp_output and option_b_json_out is not None and option_b_viz_out is not None:
            story_result["steps"]["option_b_output_json"] = str(option_b_json_out)
            story_result["steps"]["option_b_output_viz"] = str(option_b_viz_out)

        elapsed = time.time() - story_start
        story_result["elapsed_seconds"] = round(elapsed, 1)
        verdict = "[OK]" if story_result["success"] else "[WARN] ONE OR MORE OPTIONS FAILED"
        log(f"\n  {verdict} — story {story_id} finished in {elapsed:.1f}s")
        summary[story_id] = story_result

    # ── Final summary ──────────────────────────────────────────────────────────
    total_elapsed = time.time() - pipeline_start
    ok_stories = [s for s, v in summary.items() if v["success"]]
    failed_stories = [s for s, v in summary.items() if not v["success"]]

    save_json(summary, summary_path)

    log("\n" + "=" * 70)
    log("  LLM PIPELINE COMPLETE")
    log(f"  Total time  : {total_elapsed:.1f}s ({total_elapsed / 60:.1f} min)")
    log(f"  Successful  : {len(ok_stories)} stories — {ok_stories}")
    log(f"  Failed      : {len(failed_stories)} stories — {failed_stories}")
    if use_temp_output and run_output_root is not None:
        log(f"  Temp outputs: {run_output_root}")
    log(f"  Log         : {log_path}")
    log(f"  Summary     : {summary_path}")
    log("=" * 70)

    log_file.close()


if __name__ == "__main__":
    main()
