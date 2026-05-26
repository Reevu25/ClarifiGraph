"""
KG pipeline orchestrator — Steps 1 through 4.

Step 1 : Ambiguity detection from knowledge graph  (algo.process_story)
Step 2 : Dialogue generation via Gemini Flash      (GeminiStoryHelper.run_story_pipeline)
         with automatic GROQ fallback on Gemini failure
Step 3 : Post-processing via Gemini Pro            (postprocess.postprocess_relation)
         with automatic GROQ fallback on Gemini failure
Step 4 : False-positive collapse via Gemini Pro    (collapse_false_positives.process_story)
         with automatic GROQ fallback on Gemini failure

Usage (as module):
  python -m ambiguity_clarification_pipeline.run_kg_pipeline --graph path/to/graph.json
  python -m ambiguity_clarification_pipeline.run_kg_pipeline --graph ../graph.json --story-ids 5238,2006
  python -m ambiguity_clarification_pipeline.run_kg_pipeline --graph ../graph.json --skip-step2 --skip-step3 --skip-step4

The runner also extracts `outputs/stories/story_<id>.txt` and
`outputs/stories/story_<id>.json` for each requested story.
"""

import argparse
import json
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from .config import (
    DEFAULT_COQA_PATH,
    DEFAULT_GRAPH_PATH,
    DEFAULT_GEMINI_FLASH_MODEL,
    DEFAULT_GEMINI_PRO_MODEL,
    ALGO_TREE_DIR,
    CONVERSATIONAL_TREES_DIR,
    CONVERSATIONAL_DATASETS_DIR,
    TREE_VISUALIZATIONS_DIR,
    POSTPROCESSED_TREES_DIR,
    POSTPROCESSED_DATASETS_DIR,
    POSTPROCESSED_VIZ_DIR,
    COLLAPSED_TREES_DIR,
    COLLAPSED_DATASETS_DIR,
    COLLAPSED_VIZ_DIR,
    STORIES_DIR,
    PIPELINE_LOGS_DIR,
    ensure_output_dirs,
)
from .shared.data_loader import (
    get_coqa_record_for_story_id,
    load_coqa_entries,
    story_id_to_index,
)
from .shared.env_utils import (
    resolve_gemini_api_key,
    resolve_groq_api_keys,
    resolve_groq_model_candidates,
)
from .shared.gemini_client import build_gemini_groq_fallback_client
from .shared.json_utils import load_json, save_json
from .shared.tree_visualization import write_visualization

from .kg_pipeline.step1_ambiguity_detection.algo import process_story as step1_process_story
from .kg_pipeline.step2_dialogue_generation.gemini_story_helper import run_story_pipeline
from .kg_pipeline.step3_postprocessing.postprocess import (
    load_story_text,
    postprocess_relation,
    regenerate_dialogues,
    generate_relation_viz,
    _extract_relation_viz,
)
from .kg_pipeline.step4_false_positive_collapse.collapse_false_positives import (
    process_story as step4_process_story,
)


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


def _is_nonempty_text(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        return bool(path.read_text(encoding="utf-8", errors="ignore").strip())
    except Exception:
        return False


def _load_json_or_none(path: Path) -> Optional[Any]:
    if not _is_valid_json(path):
        return None
    try:
        return load_json(path)
    except Exception:
        return None


def _has_story_root(data: Any, story_id: str) -> bool:
    return isinstance(data, dict) and story_id in data and isinstance(data[story_id], dict)


def _get_story_relation_map(data: Any, story_id: str) -> Optional[Dict[str, Any]]:
    if not _has_story_root(data, story_id):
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


def _is_valid_algo_node(node: Any) -> bool:
    if not isinstance(node, dict) or not isinstance(node.get("ambiguous"), bool):
        return False

    if node["ambiguous"]:
        if not _is_string_pair_list(node.get("clarificationOptions")):
            return False
        user_map = node.get("user")
        if not isinstance(user_map, dict) or len(user_map) == 0:
            return False
        return all(_is_valid_algo_node(child) for child in user_map.values())

    return _is_string_pair_list(node.get("FinalAnswer"))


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


def _relation_set_from_dialogues(dialogues: Any, story_id: str) -> Optional[set[str]]:
    if not isinstance(dialogues, list):
        return None

    relations: set[str] = set()
    for item in dialogues:
        if not isinstance(item, dict):
            return None
        if str(item.get("story_id")) != story_id:
            continue
        relation = item.get("target_relation")
        turns = item.get("dialogue")
        if not isinstance(relation, str) or not relation.strip():
            return None
        if not isinstance(turns, list) or len(turns) == 0:
            return None
        relations.add(relation)
    return relations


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


def _story_outputs_done(story_id: str) -> bool:
    story_txt = STORIES_DIR / f"story_{story_id}.txt"
    story_json = STORIES_DIR / f"story_{story_id}.json"
    if not _is_nonempty_text(story_txt):
        return False
    payload = _load_json_or_none(story_json)
    return (
        isinstance(payload, dict)
        and str(payload.get("story_id")) == story_id
        and isinstance(payload.get("story"), str)
        and bool(payload.get("story", "").strip())
    )


def _step1_done(story_id: str) -> bool:
    algo_tree = _load_json_or_none(ALGO_TREE_DIR / f"algo_ambiguity_tree_{story_id}.json")
    relation_map = _get_story_relation_map(algo_tree, story_id)
    if relation_map is None:
        return False
    return all(_is_valid_algo_node(node) for node in relation_map.values())


def _step2_done(story_id: str) -> bool:
    dialogue_path = CONVERSATIONAL_DATASETS_DIR / f"conversational_dataset_{story_id}.json"
    tree_path = CONVERSATIONAL_TREES_DIR / f"conversational_dataset_ambiguity_tree_{story_id}.json"
    viz_path = TREE_VISUALIZATIONS_DIR / f"conversational_dataset_tree_visualization_{story_id}.txt"
    algo_path = ALGO_TREE_DIR / f"algo_ambiguity_tree_{story_id}.json"

    dialogues = _load_json_or_none(dialogue_path)
    conversational_tree = _load_json_or_none(tree_path)
    algo_tree = _load_json_or_none(algo_path)

    algo_relation_map = _get_story_relation_map(algo_tree, story_id)
    conv_relation_map = _get_story_relation_map(conversational_tree, story_id)
    if algo_relation_map is None or conv_relation_map is None:
        return False

    if len(algo_relation_map) == 0 and len(conv_relation_map) == 0 and dialogues == []:
        return _is_nonempty_text(viz_path)

    dialogue_relations = _relation_set_from_dialogues(dialogues, story_id)
    if dialogue_relations is None:
        return False

    conv_relations = set(conv_relation_map.keys())
    if conv_relations != dialogue_relations:
        return False
    if not all(_is_valid_conv_like_node(node) for node in conv_relation_map.values()):
        return False

    algo_relations = set(algo_relation_map.keys())
    if algo_relations != conv_relations:
        return False
    if not all(_is_valid_algo_node(node) for node in algo_relation_map.values()):
        return False

    return _text_contains_all_relations(viz_path, conv_relations)


def _step3_done(story_id: str) -> bool:
    tree_path = POSTPROCESSED_TREES_DIR / f"postprocessed_ambiguity_tree_{story_id}.json"
    dataset_path = POSTPROCESSED_DATASETS_DIR / f"postprocessed_dataset_{story_id}.json"
    viz_path = POSTPROCESSED_VIZ_DIR / f"postprocessed_tree_visualization_{story_id}.txt"

    cleaned_tree = _load_json_or_none(tree_path)
    cleaned_dialogues = _load_json_or_none(dataset_path)
    relation_map = _get_story_relation_map(cleaned_tree, story_id)
    if relation_map is None:
        return False

    if len(relation_map) == 0 and cleaned_dialogues == []:
        return _is_nonempty_text(viz_path)

    dialogue_relations = _relation_set_from_dialogues(cleaned_dialogues, story_id)
    if dialogue_relations is None:
        return False

    relation_names = set(relation_map.keys())
    if relation_names != dialogue_relations:
        return False
    if not all(_is_valid_conv_like_node(node) for node in relation_map.values()):
        return False

    return _text_contains_all_relations(viz_path, relation_names)


def _step4_done(story_id: str) -> bool:
    tree_path = COLLAPSED_TREES_DIR / f"collapsed_ambiguity_tree_{story_id}.json"
    dataset_path = COLLAPSED_DATASETS_DIR / f"collapsed_dataset_{story_id}.json"
    viz_path = COLLAPSED_VIZ_DIR / f"collapsed_tree_visualization_{story_id}.txt"

    collapsed_tree = _load_json_or_none(tree_path)
    collapsed_dialogues = _load_json_or_none(dataset_path)
    relation_map = _get_story_relation_map(collapsed_tree, story_id)
    if relation_map is None:
        return False

    if len(relation_map) == 0 and collapsed_dialogues == []:
        return _is_nonempty_text(viz_path)

    dialogue_relations = _relation_set_from_dialogues(collapsed_dialogues, story_id)
    if dialogue_relations is None:
        return False

    relation_names = set(relation_map.keys())
    if relation_names != dialogue_relations:
        return False
    if not all(_is_valid_conv_like_node(node) for node in relation_map.values()):
        return False

    return _text_contains_all_relations(viz_path, relation_names)


def _save_story_outputs(story_id: str, coqa_path: Path) -> None:
    coqa_entries = load_coqa_entries(coqa_path)
    record = get_coqa_record_for_story_id(story_id, coqa_entries, one_based=False)
    story_text = str(record.get("story", ""))

    STORIES_DIR.mkdir(parents=True, exist_ok=True)
    story_txt_path = STORIES_DIR / f"story_{story_id}.txt"
    story_json_path = STORIES_DIR / f"story_{story_id}.json"

    story_txt_path.write_text(story_text, encoding="utf-8")
    save_json(
        {
            "story_id": str(story_id),
            "coqa_index": story_id_to_index(str(story_id), one_based=False),
            "coqa_id": record.get("id"),
            "source": record.get("source"),
            "filename": record.get("filename") or record.get("name"),
            "story": story_text,
        },
        story_json_path,
    )


# ── Per-step runners (function-call based, no subprocess) ─────────────────────

def run_step1(story_id: str, graph: Dict[str, Any], log) -> bool:
    """Detect ambiguities from the KG and save algo ambiguity tree."""
    log(f"    Running Step 1 (ambiguity detection) for story {story_id}")
    try:
        result = step1_process_story(graph[story_id], story_id)
        algo_tree_path = ALGO_TREE_DIR / f"algo_ambiguity_tree_{story_id}.json"
        algo_tree_path.parent.mkdir(parents=True, exist_ok=True)
        save_json(result, algo_tree_path)
        relation_count = len(result.get(story_id, {}))
        log(f"    [OK] Step 1 done — {relation_count} ambiguous relation(s) → {algo_tree_path.name}")
        return True
    except Exception as exc:
        log(f"    [FAIL] Step 1 failed: {exc}")
        return False


def run_step2(
    story_id: str,
    graph: Dict[str, Any],
    coqa_path: Path,
    llm_client: Any,
    log,
) -> bool:
    """Generate dialogues from the algo tree using Gemini Flash."""
    log(f"    Running Step 2 (dialogue generation) for story {story_id}")
    try:
        # Load story text
        coqa_data = load_json(coqa_path)
        entries = coqa_data.get("data", [])
        index = int(story_id)
        story_text = entries[index]["story"]

        # Load algo tree
        algo_tree_path = ALGO_TREE_DIR / f"algo_ambiguity_tree_{story_id}.json"
        ambiguity_tree = load_json(algo_tree_path)

        algo_relations = ambiguity_tree.get(story_id, {})
        if not algo_relations:
            log(f"    [SKIP] No ambiguous relations in algo tree for story {story_id} — writing empty outputs")
            empty_tree = {story_id: {}}
            save_json(empty_tree, CONVERSATIONAL_TREES_DIR / f"conversational_dataset_ambiguity_tree_{story_id}.json")
            save_json([], CONVERSATIONAL_DATASETS_DIR / f"conversational_dataset_{story_id}.json")
            write_visualization(empty_tree, TREE_VISUALIZATIONS_DIR / f"conversational_dataset_tree_visualization_{story_id}.txt")
            return True

        result = run_story_pipeline(
            story_id=story_id,
            ambiguity_tree=ambiguity_tree,
            graph=graph,
            story_text=story_text,
            llm_client=llm_client,
            verbose=True,
        )

        ordered_tree = result["ordered_tree"]  # {story_id: {relation_name: tree_node}}
        dialogues = result["dialogues"]

        CONVERSATIONAL_TREES_DIR.mkdir(parents=True, exist_ok=True)
        CONVERSATIONAL_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        TREE_VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)

        save_json(ordered_tree, CONVERSATIONAL_TREES_DIR / f"conversational_dataset_ambiguity_tree_{story_id}.json")
        save_json(dialogues, CONVERSATIONAL_DATASETS_DIR / f"conversational_dataset_{story_id}.json")
        write_visualization(ordered_tree, TREE_VISUALIZATIONS_DIR / f"conversational_dataset_tree_visualization_{story_id}.txt")

        log(f"    [OK] Step 2 done — {len(dialogues)} dialogues generated")
        return True
    except Exception as exc:
        log(f"    [FAIL] Step 2 failed: {exc}")
        return False


def run_step3(
    story_id: str,
    gemini_model: Any,
    coqa_path: Path,
    log,
) -> bool:
    """Post-process conversational tree using Gemini Pro for naturalness."""
    log(f"    Running Step 3 (post-processing) for story {story_id}")
    try:
        tree_path = CONVERSATIONAL_TREES_DIR / f"conversational_dataset_ambiguity_tree_{story_id}.json"
        viz_path = TREE_VISUALIZATIONS_DIR / f"conversational_dataset_tree_visualization_{story_id}.txt"

        if not tree_path.exists():
            log(f"    [FAIL] Step 3: conversational tree not found: {tree_path}")
            return False

        story_text = load_story_text(story_id, coqa_path)
        full_tree = load_json(tree_path)
        story_data = full_tree.get(story_id, {})
        relation_names = list(story_data.keys())

        if not relation_names:
            log(f"    [SKIP] No relations to post-process for story {story_id}")
            save_json({story_id: {}}, POSTPROCESSED_TREES_DIR / f"postprocessed_ambiguity_tree_{story_id}.json")
            save_json([], POSTPROCESSED_DATASETS_DIR / f"postprocessed_dataset_{story_id}.json")
            write_visualization({story_id: {}}, POSTPROCESSED_VIZ_DIR / f"postprocessed_tree_visualization_{story_id}.txt")
            return True

        full_viz_text = ""
        if viz_path.exists():
            full_viz_text = viz_path.read_text(encoding="utf-8", errors="replace")

        cleaned_tree: Dict[str, Any] = {story_id: {}}
        for idx, relation_name in enumerate(relation_names, start=1):
            log(f"      [{idx}/{len(relation_names)}] Post-processing relation: {relation_name}")
            original_node = story_data[relation_name]
            relation_viz = _extract_relation_viz(full_viz_text, relation_name) or generate_relation_viz(relation_name, original_node)
            try:
                cleaned_node = postprocess_relation(gemini_model, story_text, relation_name, original_node, relation_viz)
                cleaned_tree[story_id][relation_name] = cleaned_node
            except Exception as exc:
                log(f"      [WARN] Failed to post-process '{relation_name}': {exc} — keeping original")
                cleaned_tree[story_id][relation_name] = deepcopy(original_node)

        cleaned_dialogues = regenerate_dialogues(story_id, cleaned_tree)

        POSTPROCESSED_TREES_DIR.mkdir(parents=True, exist_ok=True)
        POSTPROCESSED_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        POSTPROCESSED_VIZ_DIR.mkdir(parents=True, exist_ok=True)

        save_json(cleaned_tree, POSTPROCESSED_TREES_DIR / f"postprocessed_ambiguity_tree_{story_id}.json")
        save_json(cleaned_dialogues, POSTPROCESSED_DATASETS_DIR / f"postprocessed_dataset_{story_id}.json")
        write_visualization(cleaned_tree, POSTPROCESSED_VIZ_DIR / f"postprocessed_tree_visualization_{story_id}.txt")

        log(f"    [OK] Step 3 done — {len(cleaned_dialogues)} dialogues after post-processing")
        return True
    except Exception as exc:
        log(f"    [FAIL] Step 3 failed: {exc}")
        return False


def run_step4(
    story_id: str,
    gemini_model: Any,
    coqa_path: Path,
    log,
) -> bool:
    """Collapse false-positive ambiguity nodes using Gemini Pro."""
    log(f"    Running Step 4 (false-positive collapse) for story {story_id}")
    try:
        result = step4_process_story(story_id=story_id, model=gemini_model, coqa_path=coqa_path)
        log(f"    [OK] Step 4 done — {result.get('collapses', 0)} node(s) collapsed")
        return True
    except Exception as exc:
        log(f"    [FAIL] Step 4 failed: {exc}")
        return False


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the full KG ambiguity clarification pipeline (Steps 1-4)."
    )
    parser.add_argument(
        "--graph",
        type=str,
        default=str(DEFAULT_GRAPH_PATH),
        help="Path to graph JSON. Defaults to ambiguity_clarification_pipeline/AdjList_20.json",
    )
    parser.add_argument("--story-ids", type=str, default=None, help="Comma-separated story IDs to process (default: all)")
    parser.add_argument("--coqa-path", type=Path, default=DEFAULT_COQA_PATH)
    parser.add_argument("--gemini-api-key", type=str, default=None, help="Gemini API key")
    parser.add_argument("--groq-api-key", type=str, default=None, help="GROQ API key for fallback if Gemini fails")
    parser.add_argument("--dotenv-path", type=str, default=None, help="Path to .env file")
    parser.add_argument("--model-flash", type=str, default=DEFAULT_GEMINI_FLASH_MODEL, help="Gemini Flash model for Step 2")
    parser.add_argument("--model-pro", type=str, default=DEFAULT_GEMINI_PRO_MODEL, help="Gemini Pro model for Steps 3-4")
    parser.add_argument("--groq-model", type=str, default=None, help="Optional GROQ fallback model override")
    parser.add_argument("--skip-step1", action="store_true", help="Skip Step 1 if algo tree already exists")
    parser.add_argument("--skip-step2", action="store_true", help="Skip Step 2 if conversational tree already exists")
    parser.add_argument("--skip-step3", action="store_true", help="Skip Step 3 if post-processed outputs already exist")
    parser.add_argument("--skip-step4", action="store_true", help="Skip Step 4 if collapsed tree already exists")
    args = parser.parse_args()

    ensure_output_dirs()
    PIPELINE_LOGS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = PIPELINE_LOGS_DIR / f"kg_pipeline_{timestamp}.txt"
    summary_path = PIPELINE_LOGS_DIR / f"kg_pipeline_summary_{timestamp}.json"
    log_file = open(log_path, "w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    graph_path = Path(args.graph).resolve()
    log("=" * 70)
    log("  KG PIPELINE STARTED")
    log(f"  Time      : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  Graph     : {graph_path}")
    log(f"  Log       : {log_path}")
    log("=" * 70)

    if not graph_path.exists():
        log(f"[ERROR] Graph file not found: {graph_path}")
        log_file.close()
        sys.exit(1)

    graph_data = load_json(graph_path)
    all_story_ids = list(graph_data.keys())

    if args.story_ids:
        requested = [s.strip() for s in args.story_ids.split(",")]
        story_ids = [s for s in requested if s in all_story_ids]
        skipped = [s for s in requested if s not in all_story_ids]
        if skipped:
            log(f"[WARN] Story IDs not found in graph (skipping): {skipped}")
    else:
        story_ids = all_story_ids

    log(f"\nStories to process ({len(story_ids)}): {story_ids}\n")

    # Resolve Gemini/GROQ credentials and configure shared clients once
    log("[Setup] Resolving Gemini/GROQ configuration")
    gemini_api_key: Optional[str] = None
    try:
        gemini_api_key = resolve_gemini_api_key(
            gemini_api_key=args.gemini_api_key,
            dotenv_path=args.dotenv_path,
        )
        log("[Setup] Gemini API key configured")
    except ValueError as exc:
        log(f"[Setup] Gemini unavailable: {exc}")

    groq_api_keys: List[str] = []
    groq_models: List[str] = []
    try:
        groq_api_keys = resolve_groq_api_keys(
            groq_api_key=args.groq_api_key,
            dotenv_path=args.dotenv_path,
        )
        groq_models = resolve_groq_model_candidates(
            args.groq_model,
            dotenv_path=args.dotenv_path,
        )
        log(f"[Setup] GROQ fallback keys : {len(groq_api_keys)}")
        log(f"[Setup] GROQ fallback models: {groq_models}")
    except ValueError as exc:
        log(f"[Setup] GROQ fallback disabled: {exc}")

    log(f"[Setup] Configuring Step 2 client  : {args.model_flash}")
    step2_llm_client = build_gemini_groq_fallback_client(
        gemini_api_key=gemini_api_key,
        gemini_model_name=args.model_flash,
        groq_api_keys=groq_api_keys,
        groq_models=groq_models,
        verbose=True,
    )
    log(f"[Setup] Configuring Step 3/4 client: {args.model_pro}")
    gemini_pro_model = build_gemini_groq_fallback_client(
        gemini_api_key=gemini_api_key,
        gemini_model_name=args.model_pro,
        groq_api_keys=groq_api_keys,
        groq_models=groq_models,
        verbose=True,
    )

    summary: Dict[str, Any] = {}
    pipeline_start = time.time()

    for idx, story_id in enumerate(story_ids, start=1):
        story_start = time.time()
        log("\n" + "-" * 70)
        log(f"  STORY {idx}/{len(story_ids)}  ->  ID: {story_id}")
        log("-" * 70)

        story_result: Dict[str, Any] = {"story_id": story_id, "steps": {}, "success": True}

        # ── Step 0: Story extraction ──────────────────────────────────────────
        if _story_outputs_done(story_id):
            log(f"\n  [0/5] SKIPPED (story text already extracted for story {story_id})")
            story_result["steps"]["extract_story"] = "skipped-existing"
        else:
            log(f"\n  [0/5] Extracting story text for story {story_id}")
            try:
                _save_story_outputs(story_id, args.coqa_path)
                story_result["steps"]["extract_story"] = "ok"
                log("    [OK] Story text saved")
            except Exception as exc:
                story_result["steps"]["extract_story"] = "failed"
                log(f"    [WARN] Story extraction failed: {exc} — continuing anyway")

        # ── Step 1: Ambiguity detection ────────────────────────────────────────
        step1_exists = _step1_done(story_id)
        if step1_exists:
            log(f"\n  [1/5] SKIPPED (algo tree already exists for story {story_id})")
            story_result["steps"]["step1"] = "skipped-existing"
        elif args.skip_step1:
            log(f"\n  [1/5] SKIPPED (--skip-step1 set)")
            story_result["steps"]["step1"] = "skipped"
        else:
            log(f"\n  [1/5] Step 1: Ambiguity detection for story {story_id}")
            ok = run_step1(story_id, graph_data, log)
            story_result["steps"]["step1"] = "ok" if ok else "failed"
            if not ok:
                story_result["success"] = False
                log(f"\n  [WARN] Step 1 failed — skipping remaining steps for story {story_id}")
                summary[story_id] = story_result
                continue

        # ── Step 2: Dialogue generation ────────────────────────────────────────
        step2_exists = _step2_done(story_id)
        if step2_exists:
            log(f"\n  [2/5] SKIPPED (conversational tree already exists for story {story_id})")
            story_result["steps"]["step2"] = "skipped-existing"
        elif args.skip_step2:
            log(f"\n  [2/5] SKIPPED (--skip-step2 set)")
            story_result["steps"]["step2"] = "skipped"
        else:
            log(f"\n  [2/5] Step 2: Dialogue generation for story {story_id}")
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
                log(f"\n  [WARN] Step 2 failed — skipping Steps 3-4 for story {story_id}")
                summary[story_id] = story_result
                continue

        # ── Step 3: Post-processing ────────────────────────────────────────────
        step3_exists = _step3_done(story_id)
        if step3_exists:
            log(f"\n  [3/5] SKIPPED (post-processed outputs already exist for story {story_id})")
            story_result["steps"]["step3"] = "skipped-existing"
        elif args.skip_step3:
            log(f"\n  [3/5] SKIPPED (--skip-step3 set)")
            story_result["steps"]["step3"] = "skipped"
        else:
            log(f"\n  [3/5] Step 3: Post-processing for story {story_id}")
            ok = run_step3(
                story_id=story_id,
                gemini_model=gemini_pro_model,
                coqa_path=args.coqa_path,
                log=log,
            )
            story_result["steps"]["step3"] = "ok" if ok else "failed"
            if not ok:
                log(f"\n  [WARN] Step 3 failed — continuing to Step 4 anyway")
                story_result["success"] = False

        # ── Step 4: False-positive collapse ────────────────────────────────────
        step4_exists = _step4_done(story_id)
        if step4_exists:
            log(f"\n  [4/5] SKIPPED (collapsed tree already exists for story {story_id})")
            story_result["steps"]["step4"] = "skipped-existing"
        elif args.skip_step4:
            log(f"\n  [4/5] SKIPPED (--skip-step4 set)")
            story_result["steps"]["step4"] = "skipped"
        else:
            log(f"\n  [4/5] Step 4: False-positive collapse for story {story_id}")
            ok = run_step4(
                story_id=story_id,
                gemini_model=gemini_pro_model,
                coqa_path=args.coqa_path,
                log=log,
            )
            story_result["steps"]["step4"] = "ok" if ok else "failed"
            if not ok:
                log(f"\n  [WARN] Step 4 failed for story {story_id}")
                story_result["success"] = False

        elapsed = time.time() - story_start
        story_result["elapsed_seconds"] = round(elapsed, 1)
        verdict = "[OK]" if story_result["success"] else "[WARN] SOME STEPS FAILED"
        log(f"\n  {verdict} — story {story_id} finished in {elapsed:.1f}s")
        summary[story_id] = story_result

    # ── Final summary ──────────────────────────────────────────────────────────
    total_elapsed = time.time() - pipeline_start
    ok_stories = [s for s, v in summary.items() if v["success"]]
    failed_stories = [s for s, v in summary.items() if not v["success"]]

    save_json(summary, summary_path)

    log("\n" + "=" * 70)
    log("  KG PIPELINE COMPLETE")
    log(f"  Total time  : {total_elapsed:.1f}s ({total_elapsed / 60:.1f} min)")
    log(f"  Successful  : {len(ok_stories)} stories — {ok_stories}")
    log(f"  Failed      : {len(failed_stories)} stories — {failed_stories}")
    log(f"  Log         : {log_path}")
    log(f"  Summary     : {summary_path}")
    log("=" * 70)

    log_file.close()


if __name__ == "__main__":
    main()
