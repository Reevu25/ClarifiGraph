"""
End-to-end orchestrator for the full ambiguity clarification workflow.

Runs, in order:
  1. KG pipeline (Steps 1-4)
  2. LLM baselines (Option A + Option B)
  3. Evaluation (Option A and/or Option B)

Supports either:
  - a graph collection keyed by story IDs, or
  - a single-story graph file when paired with exactly one story ID.

Examples:
  python -m ambiguity_clarification_pipeline.run_full_pipeline --graph ../graph.json --story-id 5238
  python -m ambiguity_clarification_pipeline.run_full_pipeline --graph ../graph.json
"""

import argparse
import subprocess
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
    DEFAULT_GEMINI_FLASH_MODEL,
    DEFAULT_GEMINI_PRO_MODEL,
    DEFAULT_GRAPH_PATH,
    PIPELINE_LOGS_DIR,
    ensure_output_dirs,
)
from .run_kg_pipeline import (
    _save_story_outputs,
    _step1_done,
    _step2_done,
    _step3_done,
    _step4_done,
    _story_outputs_done,
    run_step1,
    run_step2,
    run_step3,
    run_step4,
)
from .run_llm_pipeline import _option_a_done, _option_b_done, run_option_a, run_option_b
from .shared.env_utils import (
    resolve_gemini_api_key,
    resolve_groq_api_keys,
    resolve_groq_model_candidates,
)
from .shared.gemini_client import build_gemini_groq_fallback_client
from .shared.json_utils import load_json, save_json

import ambiguity_clarification_pipeline.llm_pipeline.option_a.generate_model_response as option_a_mod
import ambiguity_clarification_pipeline.llm_pipeline.option_b.generate_direct_llm_response as option_b_mod


def parse_story_ids(story_id: Optional[str], story_ids: Optional[str]) -> List[str]:
    parsed: List[str] = []
    if story_id:
        parsed.extend([story_id.strip()])
    if story_ids:
        parsed.extend([item.strip() for item in story_ids.split(",") if item.strip()])
    return list(dict.fromkeys([item for item in parsed if item]))


def _looks_like_single_graph(data: Any) -> bool:
    if not isinstance(data, dict) or not data:
        return False
    first_value = next(iter(data.values()))
    return isinstance(first_value, list)


def load_requested_graphs(graph_path: Path, requested_story_ids: List[str]) -> tuple[Dict[str, Any], List[str], List[str]]:
    raw_graph_data = load_json(graph_path)

    if _looks_like_single_graph(raw_graph_data):
        if len(requested_story_ids) != 1:
            raise ValueError(
                "This graph file looks like a single-story adjacency list. "
                "Pass exactly one numeric story ID with --story-id or --story-ids."
            )
        story_id = requested_story_ids[0]
        return {story_id: raw_graph_data}, [story_id], []

    if not isinstance(raw_graph_data, dict):
        raise ValueError("Graph JSON must be a dictionary.")

    graph_data = {str(story_id): graph for story_id, graph in raw_graph_data.items()}
    all_story_ids = list(graph_data.keys())
    if not requested_story_ids:
        return graph_data, all_story_ids, []

    matched_story_ids = [story_id for story_id in requested_story_ids if story_id in graph_data]
    missing_story_ids = [story_id for story_id in requested_story_ids if story_id not in graph_data]
    filtered_graph_data = {story_id: graph_data[story_id] for story_id in matched_story_ids}
    return filtered_graph_data, matched_story_ids, missing_story_ids


def ensure_numeric_story_ids(story_ids: List[str]) -> None:
    for story_id in story_ids:
        try:
            int(story_id)
        except ValueError as exc:
            raise ValueError(
                f"Story ID '{story_id}' is not numeric. The full runner needs numeric CoQA-aligned story IDs."
            ) from exc


def run_evaluation_mode(story_id: str, mode: str, quiet: bool, log) -> str:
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
    except subprocess.TimeoutExpired:
        log(f"    [FAIL] Evaluation {mode}: timed out")
        return "failed"
    except Exception as exc:
        log(f"    [FAIL] Evaluation {mode}: {exc}")
        return "failed"

    combined_output = f"{result.stdout}\n{result.stderr}"
    if not quiet:
        for block in (result.stdout, result.stderr):
            if not block:
                continue
            for line in block.rstrip().splitlines():
                log(f"      {line}")

    if result.returncode != 0:
        log(f"    [FAIL] Evaluation {mode} failed with exit code {result.returncode}")
        return "failed"

    if "SKIPPING Story" in combined_output:
        log(f"    [SKIP] Evaluation {mode} skipped")
        return "skipped"

    log(f"    [OK] Evaluation {mode} complete")
    return "ok"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run KG pipeline, LLM baselines, and evaluation in one go."
    )
    parser.add_argument(
        "--graph",
        type=Path,
        default=DEFAULT_GRAPH_PATH,
        help="Path to graph JSON. Defaults to ambiguity_clarification_pipeline/AdjList_20.json.",
    )
    parser.add_argument("--story-id", type=str, default=None, help="Single story ID to process.")
    parser.add_argument("--story-ids", type=str, default=None, help="Comma-separated story IDs to process.")
    parser.add_argument("--coqa-path", type=Path, default=DEFAULT_COQA_PATH)
    parser.add_argument("--gemini-api-key", type=str, default=None, help="Gemini API key.")
    parser.add_argument("--groq-api-key", type=str, default=None, help="GROQ API key.")
    parser.add_argument("--dotenv-path", type=str, default=None, help="Path to .env file.")
    parser.add_argument("--model-flash", type=str, default=DEFAULT_GEMINI_FLASH_MODEL, help="Gemini Flash model for Step 2.")
    parser.add_argument("--model-pro", type=str, default=DEFAULT_GEMINI_PRO_MODEL, help="Gemini Pro model for Steps 3-4.")
    parser.add_argument("--groq-model", type=str, default=None, help="Optional GROQ model override.")
    parser.add_argument("--eval-mode", choices=["option_a", "option_b", "both"], default="both")
    parser.add_argument("--skip-kg", action="store_true", help="Skip the KG pipeline and use existing outputs.")
    parser.add_argument("--skip-llm", action="store_true", help="Skip the LLM baselines and use existing outputs.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip evaluation.")
    parser.add_argument("--skip-step1", action="store_true", help="Skip KG Step 1 if not already present.")
    parser.add_argument("--skip-step2", action="store_true", help="Skip KG Step 2 if not already present.")
    parser.add_argument("--skip-step3", action="store_true", help="Skip KG Step 3 if not already present.")
    parser.add_argument("--skip-step4", action="store_true", help="Skip KG Step 4 if not already present.")
    parser.add_argument("--skip-option-a", action="store_true", help="Skip LLM Option A.")
    parser.add_argument("--skip-option-b", action="store_true", help="Skip LLM Option B.")
    parser.add_argument("--trimmed-chat", action="store_true", help="Use trimmed history for Option A and B prompts.")
    parser.add_argument("--quiet-children", action="store_true", help="Reduce detailed Option A/B logs.")
    parser.add_argument("--quiet-eval", action="store_true", help="Suppress detailed evaluation output.")
    parser.add_argument("--stop-on-error", action="store_true", help="Stop after the first story with a failure.")
    args = parser.parse_args()

    if args.skip_option_a and args.skip_option_b and not args.skip_llm:
        print("ERROR: Both --skip-option-a and --skip-option-b are set, so there is no LLM work to run.")
        sys.exit(1)

    if args.skip_eval and args.eval_mode != "both":
        print("WARNING: --eval-mode is ignored because --skip-eval is set.")

    ensure_output_dirs()
    PIPELINE_LOGS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = PIPELINE_LOGS_DIR / f"full_pipeline_{timestamp}.txt"
    summary_path = PIPELINE_LOGS_DIR / f"full_pipeline_summary_{timestamp}.json"
    log_file = open(log_path, "w", encoding="utf-8")

    def log(message: str) -> None:
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    requested_story_ids = parse_story_ids(args.story_id, args.story_ids)
    graph_path = args.graph.resolve()

    log("=" * 70)
    log("  FULL PIPELINE STARTED")
    log(f"  Time      : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  Graph     : {graph_path}")
    log(f"  Log       : {log_path}")
    log("=" * 70)

    if not graph_path.exists():
        log(f"[ERROR] Graph file not found: {graph_path}")
        log_file.close()
        sys.exit(1)

    try:
        graph_data, story_ids, missing_story_ids = load_requested_graphs(graph_path, requested_story_ids)
        ensure_numeric_story_ids(story_ids)
    except Exception as exc:
        log(f"[ERROR] Could not load requested graph data: {exc}")
        log_file.close()
        sys.exit(1)

    if missing_story_ids:
        log(f"[WARN] Story IDs not found in graph (skipping): {missing_story_ids}")

    if not story_ids:
        log("[ERROR] No valid story IDs remain to process.")
        log_file.close()
        sys.exit(1)

    log(f"\nStories to process ({len(story_ids)}): {story_ids}\n")

    # Shared setup for KG pipeline
    step2_llm_client = None
    gemini_pro_model = None
    if not args.skip_kg:
        log("[Setup] Resolving KG pipeline model configuration")
        gemini_api_key: Optional[str] = None
        try:
            gemini_api_key = resolve_gemini_api_key(
                gemini_api_key=args.gemini_api_key,
                dotenv_path=args.dotenv_path,
            )
            log("[Setup] Gemini API key configured")
        except ValueError as exc:
            log(f"[Setup] Gemini unavailable: {exc}")

        kg_groq_api_keys: List[str] = []
        kg_groq_models: List[str] = []
        try:
            kg_groq_api_keys = resolve_groq_api_keys(
                groq_api_key=args.groq_api_key,
                dotenv_path=args.dotenv_path,
            )
            kg_groq_models = resolve_groq_model_candidates(
                args.groq_model,
                dotenv_path=args.dotenv_path,
            )
            log(f"[Setup] KG fallback GROQ keys : {len(kg_groq_api_keys)}")
            log(f"[Setup] KG fallback GROQ models: {kg_groq_models}")
        except ValueError as exc:
            log(f"[Setup] KG fallback GROQ unavailable: {exc}")

        if not gemini_api_key and not kg_groq_api_keys:
            log("[ERROR] KG pipeline requires Gemini or GROQ fallback credentials.")
            log_file.close()
            sys.exit(1)

        try:
            step2_llm_client = build_gemini_groq_fallback_client(
                gemini_api_key=gemini_api_key,
                gemini_model_name=args.model_flash,
                groq_api_keys=kg_groq_api_keys,
                groq_models=kg_groq_models,
                verbose=True,
            )
            gemini_pro_model = build_gemini_groq_fallback_client(
                gemini_api_key=gemini_api_key,
                gemini_model_name=args.model_pro,
                groq_api_keys=kg_groq_api_keys,
                groq_models=kg_groq_models,
                verbose=True,
            )
        except Exception as exc:
            log(f"[ERROR] Failed to configure KG pipeline clients: {exc}")
            log_file.close()
            sys.exit(1)

    # Shared setup for LLM baselines
    llm_model_name: Optional[str] = None
    if not args.skip_llm:
        log("[Setup] Resolving LLM baseline configuration")
        try:
            llm_api_keys = resolve_groq_api_keys(
                groq_api_key=args.groq_api_key,
                dotenv_path=args.dotenv_path,
            )
            llm_model_candidates = resolve_groq_model_candidates(
                args.groq_model,
                dotenv_path=args.dotenv_path,
            )
        except ValueError as exc:
            log(f"[ERROR] LLM baselines require GROQ credentials: {exc}")
            log_file.close()
            sys.exit(1)

        llm_model_name = llm_model_candidates[0]
        log(f"[Setup] LLM API keys configured: {len(llm_api_keys)}")
        log(f"[Setup] LLM model candidates   : {llm_model_candidates}")

        option_a_mod.set_verbose(not args.quiet_children)
        option_b_mod.set_verbose(not args.quiet_children)
        option_a_mod.set_trimmed_chat(args.trimmed_chat)
        option_b_mod.set_trimmed_chat(args.trimmed_chat)
        option_a_mod.init_client(llm_api_keys, llm_model_candidates)
        option_b_mod.init_client(llm_api_keys, llm_model_candidates)

    evaluation_modes = ["option_a", "option_b"] if args.eval_mode == "both" else [args.eval_mode]

    summary: Dict[str, Any] = {}
    pipeline_start = time.time()

    for index, story_id in enumerate(story_ids, start=1):
        story_start = time.time()
        story_result: Dict[str, Any] = {"story_id": story_id, "steps": {}, "success": True}

        log("\n" + "-" * 70)
        log(f"  STORY {index}/{len(story_ids)}  ->  ID: {story_id}")
        log("-" * 70)

        # Step 0: restore story text output
        if _story_outputs_done(story_id):
            log(f"\n  [0/7] SKIPPED (story text already extracted for story {story_id})")
            story_result["steps"]["extract_story"] = "skipped-existing"
        else:
            log(f"\n  [0/7] Extracting story text for story {story_id}")
            try:
                _save_story_outputs(story_id, args.coqa_path)
                story_result["steps"]["extract_story"] = "ok"
                log("    [OK] Story text saved")
            except Exception as exc:
                story_result["steps"]["extract_story"] = "failed"
                story_result["success"] = False
                log(f"    [WARN] Story extraction failed: {exc}")

        # KG pipeline
        if args.skip_kg:
            log("\n  [KG] SKIPPED (--skip-kg set)")
            story_result["steps"]["kg"] = "skipped"
        else:
            step1_exists = _step1_done(story_id)
            if step1_exists:
                log(f"\n  [1/7] SKIPPED (algo tree already exists for story {story_id})")
                story_result["steps"]["step1"] = "skipped-existing"
            elif args.skip_step1:
                log("\n  [1/7] SKIPPED (--skip-step1 set)")
                story_result["steps"]["step1"] = "skipped"
            else:
                log(f"\n  [1/7] Step 1: Ambiguity detection for story {story_id}")
                ok = run_step1(story_id, graph_data, log)
                story_result["steps"]["step1"] = "ok" if ok else "failed"
                if not ok:
                    story_result["success"] = False

            step2_exists = _step2_done(story_id)
            if step2_exists:
                log(f"\n  [2/7] SKIPPED (conversational tree already exists for story {story_id})")
                story_result["steps"]["step2"] = "skipped-existing"
            elif args.skip_step2:
                log("\n  [2/7] SKIPPED (--skip-step2 set)")
                story_result["steps"]["step2"] = "skipped"
            elif story_result["steps"].get("step1") == "failed":
                log("\n  [2/7] SKIPPED (Step 1 failed)")
                story_result["steps"]["step2"] = "skipped-prereq"
            else:
                log(f"\n  [2/7] Step 2: Dialogue generation for story {story_id}")
                ok = run_step2(
                    story_id=story_id,
                    graph=graph_data,
                    coqa_path=args.coqa_path,
                    llm_client=step2_llm_client,
                    log=log,
                )
                story_result["steps"]["step2"] = "ok" if ok else "failed"
                if not ok:
                    story_result["success"] = False

            step3_exists = _step3_done(story_id)
            if step3_exists:
                log(f"\n  [3/7] SKIPPED (post-processed outputs already exist for story {story_id})")
                story_result["steps"]["step3"] = "skipped-existing"
            elif args.skip_step3:
                log("\n  [3/7] SKIPPED (--skip-step3 set)")
                story_result["steps"]["step3"] = "skipped"
            elif story_result["steps"].get("step2") == "failed":
                log("\n  [3/7] SKIPPED (Step 2 failed)")
                story_result["steps"]["step3"] = "skipped-prereq"
            else:
                log(f"\n  [3/7] Step 3: Post-processing for story {story_id}")
                ok = run_step3(
                    story_id=story_id,
                    gemini_model=gemini_pro_model,
                    coqa_path=args.coqa_path,
                    log=log,
                )
                story_result["steps"]["step3"] = "ok" if ok else "failed"
                if not ok:
                    story_result["success"] = False

            step4_exists = _step4_done(story_id)
            if step4_exists:
                log(f"\n  [4/7] SKIPPED (collapsed tree already exists for story {story_id})")
                story_result["steps"]["step4"] = "skipped-existing"
            elif args.skip_step4:
                log("\n  [4/7] SKIPPED (--skip-step4 set)")
                story_result["steps"]["step4"] = "skipped"
            elif story_result["steps"].get("step3") == "failed":
                log("\n  [4/7] SKIPPED (Step 3 failed)")
                story_result["steps"]["step4"] = "skipped-prereq"
            else:
                log(f"\n  [4/7] Step 4: False-positive collapse for story {story_id}")
                ok = run_step4(
                    story_id=story_id,
                    gemini_model=gemini_pro_model,
                    coqa_path=args.coqa_path,
                    log=log,
                )
                story_result["steps"]["step4"] = "ok" if ok else "failed"
                if not ok:
                    story_result["success"] = False

        # LLM baselines
        if args.skip_llm:
            log("\n  [5/7] SKIPPED (--skip-llm set)")
            story_result["steps"]["llm"] = "skipped"
        else:
            if args.skip_option_a:
                log("\n  [5A/7] SKIPPED (--skip-option-a set)")
                story_result["steps"]["option_a"] = "skipped"
            elif _option_a_done(story_id):
                log(f"\n  [5A/7] SKIPPED (Option A output already exists for story {story_id})")
                story_result["steps"]["option_a"] = "skipped-existing"
            else:
                log(f"\n  [5A/7] Option A for story {story_id}")
                ok = run_option_a(
                    story_id=story_id,
                    coqa_path=args.coqa_path,
                    model_name=llm_model_name,
                    output_path=None,
                    visualization_path=None,
                    log=log,
                )
                story_result["steps"]["option_a"] = "ok" if ok else "failed"
                if not ok:
                    story_result["success"] = False

            if args.skip_option_b:
                log("\n  [5B/7] SKIPPED (--skip-option-b set)")
                story_result["steps"]["option_b"] = "skipped"
            elif _option_b_done(story_id):
                log(f"\n  [5B/7] SKIPPED (Option B output already exists for story {story_id})")
                story_result["steps"]["option_b"] = "skipped-existing"
            else:
                log(f"\n  [5B/7] Option B for story {story_id}")
                ok = run_option_b(
                    story_id=story_id,
                    coqa_path=args.coqa_path,
                    model_name=llm_model_name,
                    output_path=None,
                    visualization_path=None,
                    log=log,
                )
                story_result["steps"]["option_b"] = "ok" if ok else "failed"
                if not ok:
                    story_result["success"] = False

        # Evaluation
        if args.skip_eval:
            log("\n  [6/7] SKIPPED (--skip-eval set)")
            story_result["steps"]["evaluation"] = "skipped"
        else:
            log(f"\n  [6/7] Evaluation for story {story_id}")
            evaluation_results: Dict[str, str] = {}
            for mode in evaluation_modes:
                status = run_evaluation_mode(story_id, mode, quiet=args.quiet_eval, log=log)
                evaluation_results[mode] = status
                if status == "failed":
                    story_result["success"] = False
            story_result["steps"]["evaluation"] = evaluation_results

        elapsed = time.time() - story_start
        story_result["elapsed_seconds"] = round(elapsed, 1)
        verdict = "[OK]" if story_result["success"] else "[WARN] SOME STAGES FAILED"
        log(f"\n  {verdict} — story {story_id} finished in {elapsed:.1f}s")
        summary[story_id] = story_result

        if args.stop_on_error and not story_result["success"]:
            log("\n[STOP] --stop-on-error triggered")
            break

    total_elapsed = time.time() - pipeline_start
    ok_stories = [story_id for story_id, result in summary.items() if result["success"]]
    failed_stories = [story_id for story_id, result in summary.items() if not result["success"]]

    save_json(summary, summary_path)

    log("\n" + "=" * 70)
    log("  FULL PIPELINE COMPLETE")
    log(f"  Total time  : {total_elapsed:.1f}s ({total_elapsed / 60:.1f} min)")
    log(f"  Successful  : {len(ok_stories)} stories — {ok_stories}")
    log(f"  Failed      : {len(failed_stories)} stories — {failed_stories}")
    log(f"  Log         : {log_path}")
    log(f"  Summary     : {summary_path}")
    log("=" * 70)

    log_file.close()

    if failed_stories:
        sys.exit(1)


if __name__ == "__main__":
    main()
