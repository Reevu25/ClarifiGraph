"""
KG pipeline orchestrator — v2 (adds OpenRouter LLM backend).

Steps 1–4 are identical in logic to run_kg_pipeline.py.
The only change is the LLM client priority chain:

    Gemini → GROQ → OpenRouter

OpenRouter is tried last, so existing Gemini / GROQ configs keep working
with zero changes.  Set only OPENROUTER_API_KEY / OPENROUTER_MODEL in .env
to use OpenRouter exclusively.

Usage (as module):
  python -m ambiguity_clarification_pipeline.run_kg_pipeline_v2 --graph path/to/graph.json --model openrouter/nvidia/nemotron-3-super-120b-a12b:free
  python -m ambiguity_clarification_pipeline.run_kg_pipeline_v2 --story-ids 5238,2006
  python -m ambiguity_clarification_pipeline.run_kg_pipeline_v2 --openrouter-api-key sk-or-... --openrouter-model openrouter/nvidia/nemotron-3-super-120b-a12b:free
  USE THIS : python -m ambiguity_clarification_pipeline_test.run_kg_pipeline_v2 --graph ambiguity_clarification_pipeline_test/coqa_kg_models/coqa_abg_kg_claude.json --story-ids 3atthhxxwaog97pt5m8w48sphziix0  --openrouter-api-key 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 --openrouter-model openrouter/deepseek/deepseek-v4-pro --openrouter-provider deepseek

  # Shorthand: --model openrouter/<model-id> sets the OpenRouter model and enables OpenRouter mode.
  # The OpenRouter API key is still required (via --openrouter-api-key or OPENROUTER_API_KEY in .env).
  python -m ambiguity_clarification_pipeline_test.run_kg_pipeline_v2 --graph path/to/graph.json --model openrouter/nvidia/nemotron-3-super-120b-a12b:free
  python -m ambiguity_clarification_pipeline_test.run_kg_pipeline_v2 --graph path/to/graph.json --story-ids 3679 --model openrouter/meta-llama/llama-3.3-70b-instruct:free
"""

import argparse
import json
import re
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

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
    find_coqa_index_by_id,
    get_coqa_record_for_story_id,
    load_coqa_entries,
    story_id_to_index,
)
from .shared.env_utils_v2 import (
    resolve_gemini_api_key,
    resolve_groq_api_keys,
    resolve_groq_model_candidates,
    resolve_openrouter_api_keys,
    resolve_openrouter_model_candidates,
)
from .shared.gemini_client import (
    GeminiGroqFallbackClient,
    configure_gemini_model,
    _TextResponse,
)
from .shared.openrouter_client import OpenRouterLLMClient
from .shared.json_utils import load_json, save_json
from .shared.tree_visualization import write_visualization

from .kg_pipeline.step1_ambiguity_detection.algo import process_story as step1_process_story
from .kg_pipeline.step2a_prior_turns import (
    build_reverse_graph,
    find_shared_context_edges,
    generate_prior_turns_for_relation,
    judge_contextual_ambiguity,
)
from .kg_pipeline.step2_dialogue_generation.dialogue_generator import run_story_pipeline
from .kg_pipeline.step3_postprocessing.postprocess_v2 import (
    load_story_text,
    postprocess_relation,
    regenerate_dialogues,
    generate_relation_viz,
    _extract_relation_viz,
    build_llm_client as build_step3_client,
)
from .kg_pipeline.step4_false_positive_collapse.collapse_false_positives_v2 import (
    process_story as step4_process_story,
)


# ── LLM client factory ────────────────────────────────────────────────────────

def _build_client(
    gemini_api_key: Optional[str],
    gemini_model_name: str,
    groq_api_keys: List[str],
    groq_models: List[str],
    openrouter_api_keys: List[str],
    openrouter_models: List[str],
    verbose: bool = True,
    openrouter_explicit: bool = False,
    openrouter_providers: Optional[List[str]] = None,
) -> Any:
    """Gemini → GROQ → OpenRouter priority chain.

    If ``openrouter_explicit`` is True (i.e. --openrouter-api-key was passed on the
    CLI), OpenRouter is tried first and GROQ is skipped entirely.  This prevents
    placeholder GROQ keys in .env from being tried before the intended backend.

    If ``openrouter_providers`` is non-empty (i.e. --openrouter-provider was passed),
    the caller wants requests pinned to a specific upstream provider on OpenRouter
    (e.g. DeepSeek).  In that case OpenRouter is used exclusively — Gemini and GROQ
    are skipped entirely — so that no request can be served by a different backend.
    """
    openrouter_providers = openrouter_providers or []
    has_gemini = bool((gemini_api_key or "").strip())

    # When a specific OpenRouter provider is pinned, route exclusively through
    # OpenRouter — never fall back to Gemini/GROQ, which would defeat the point
    # of selecting one provider.
    if openrouter_providers:
        if openrouter_api_keys and openrouter_models:
            return _OpenRouterShim(
                OpenRouterLLMClient(
                    api_keys=openrouter_api_keys,
                    models=openrouter_models,
                    verbose=verbose,
                    providers=openrouter_providers,
                )
            )
        raise ValueError(
            "An OpenRouter provider was pinned (--openrouter-provider) but no valid "
            "OpenRouter keys/models were found. Provide --openrouter-api-key and "
            "--openrouter-model (or set OPENROUTER_API_KEY / OPENROUTER_MODEL)."
        )

    # When OpenRouter was explicitly requested, skip straight to it (after Gemini).
    if openrouter_explicit:
        gemini_model = None
        gemini_init_error: Optional[Exception] = None
        if has_gemini:
            try:
                gemini_model = configure_gemini_model(gemini_api_key, gemini_model_name)
            except Exception as exc:
                gemini_init_error = exc

        if gemini_model is not None:
            # Gemini available — still wrap in fallback but without GROQ
            return GeminiGroqFallbackClient(
                gemini_model=gemini_model,
                gemini_model_name=gemini_model_name,
                groq_api_keys=[],
                groq_models=[],
                verbose=verbose,
                gemini_init_error=gemini_init_error,
            )

        if openrouter_api_keys and openrouter_models:
            return _OpenRouterShim(
                OpenRouterLLMClient(
                    api_keys=openrouter_api_keys,
                    models=openrouter_models,
                    verbose=verbose,
                    providers=openrouter_providers,
                )
            )

        raise ValueError(
            "OpenRouter was requested (--openrouter-api-key) but no valid keys/models found."
        )

    # Default priority: Gemini → GROQ → OpenRouter
    has_groq = bool(groq_api_keys)

    gemini_model = None
    gemini_init_error = None
    if has_gemini:
        try:
            gemini_model = configure_gemini_model(gemini_api_key, gemini_model_name)
        except Exception as exc:
            gemini_init_error = exc

    if gemini_model is not None or has_groq:
        return GeminiGroqFallbackClient(
            gemini_model=gemini_model,
            gemini_model_name=gemini_model_name,
            groq_api_keys=groq_api_keys,
            groq_models=groq_models,
            verbose=verbose,
            gemini_init_error=gemini_init_error,
        )

    if openrouter_api_keys and openrouter_models:
        return _OpenRouterShim(
            OpenRouterLLMClient(
                api_keys=openrouter_api_keys,
                models=openrouter_models,
                verbose=verbose,
                providers=openrouter_providers,
            )
        )

    raise ValueError(
        "No LLM backend configured. Provide at least one of: "
        "Gemini API key, GROQ API key, or OpenRouter API key."
    )


class _OpenRouterShim:
    """Wraps OpenRouterLLMClient to expose the GeminiGroqFallbackClient interface."""

    def __init__(self, client: OpenRouterLLMClient) -> None:
        self._client = client

    def generate_text(self, prompt: str, label: str = "", verbose: Optional[bool] = None) -> str:
        if label and (verbose is None or verbose):
            print(f"  [LLM] {label} [OpenRouter]", flush=True)
        return self._client.call(prompt)

    def generate_content(self, prompt: str) -> Any:
        return _TextResponse(self.generate_text(prompt, verbose=False))


# ── Skip-check helpers ────────────────────────────────────────────────────────
# (identical to run_kg_pipeline.py — copied verbatim so v2 is self-contained)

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


def _relation_set_from_dialogues(dialogues: Any, story_id: str) -> Optional[set]:
    if not isinstance(dialogues, list):
        return None
    relations: set = set()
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


def _text_contains_all_relations(path: Path, relation_names: set) -> bool:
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


def _saved_prior_turns_k(dialogues: Any) -> Optional[int]:
    """Read the ``prior_turns_k`` metadata stamped onto each dialogue record.

    Returns the value if all records agree, otherwise ``None`` (treated as
    cache-miss). ``None`` is also returned for an empty list.
    """
    if not isinstance(dialogues, list) or not dialogues:
        return None
    ks = {d.get("prior_turns_k") for d in dialogues if isinstance(d, dict)}
    if len(ks) != 1:
        return None
    (only,) = ks
    return only if isinstance(only, int) else None


def _step2_done(story_id: str, requested_k: int) -> bool:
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

    # Step 2 keeps only a SUBSET of the ambiguous-root relations: it drops
    # non-ambiguous roots, relations left with <2 branches after dedup, and
    # (answer-aware Step 2b) relations whose branches all resolve to the same
    # answer. So require conv_relations ⊆ ambiguous_algo_relations rather than
    # equality — equality would force a perpetual re-run whenever Step 2
    # legitimately dropped a relation.
    ambiguous_algo_relations = {
        rel for rel, node in algo_relation_map.items()
        if isinstance(node, dict) and node.get("ambiguous") is True
    }
    if not conv_relations <= ambiguous_algo_relations:
        return False
    if not all(_is_valid_algo_node(node) for node in algo_relation_map.values()):
        return False

    if not _text_contains_all_relations(viz_path, conv_relations):
        return False

    # Invalidate cache when the stamped prior-turns K does not match the request.
    # Only meaningful when dialogues exist; an all-dropped story legitimately has
    # none, and an empty list carries no K to compare.
    if dialogues:
        saved_k = _saved_prior_turns_k(dialogues)
        if saved_k != requested_k:
            return False
    return True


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
    collapsed_records = _load_json_or_none(dataset_path)
    relation_map = _get_story_relation_map(collapsed_tree, story_id)
    if relation_map is None:
        return False

    if len(relation_map) == 0 and collapsed_records == []:
        return _is_nonempty_text(viz_path)

    # Step 4 now emits the nested per-ambiguity training format. One record per
    # ambiguous-rooted relation in the collapsed tree.
    dataset_relations = _nested_dataset_relation_set(collapsed_records, story_id)
    if dataset_relations is None:
        return False

    ambiguous_tree_relations = {
        rel for rel, node in relation_map.items()
        if isinstance(node, dict) and node.get("ambiguous") is True
    }
    if ambiguous_tree_relations != dataset_relations:
        return False
    if not all(_is_valid_conv_like_node(node) for node in relation_map.values()):
        return False

    return _text_contains_all_relations(viz_path, set(relation_map.keys()))


def _nested_dataset_relation_set(records: Any, story_id: str) -> Optional[set]:
    """Validate the nested training format and return its set of target relations.

    Returns ``None`` if any record fails schema validation; caller treats as
    cache-miss and re-runs Step 4.
    """
    if not isinstance(records, list):
        return None
    relations: set = set()
    for rec in records:
        if not isinstance(rec, dict):
            return None
        if str(rec.get("story_id")) != story_id:
            return None
        if rec.get("ambiguous") is not True:
            return None
        target = rec.get("target_relation")
        if not isinstance(target, str) or not target.strip():
            return None
        if not isinstance(rec.get("ambiguous_user_question"), str):
            return None
        if not isinstance(rec.get("clarification_question"), str):
            return None
        branches = rec.get("branches")
        if not isinstance(branches, list) or len(branches) < 2:
            return None
        if not all(_is_valid_nested_branch(b) for b in branches):
            return None
        relations.add(target)
    return relations


def _is_valid_nested_branch(branch: Any) -> bool:
    if not isinstance(branch, dict):
        return False
    if not isinstance(branch.get("reply"), str):
        return False
    if not isinstance(branch.get("prior_turns"), list):
        return False
    is_amb = branch.get("ambiguous")
    if is_amb is True:
        if not isinstance(branch.get("clarification_question"), str):
            return False
        children = branch.get("branches")
        if not isinstance(children, list) or len(children) < 2:
            return False
        return all(_is_valid_nested_branch(c) for c in children)
    if is_amb is False:
        return isinstance(branch.get("final_answer"), str)
    return False


def _save_story_outputs(story_id: str, coqa_path: Path) -> None:
    coqa_entries = load_coqa_entries(coqa_path)
    record = get_coqa_record_for_story_id(story_id, coqa_entries, one_based=False)
    story_text = str(record.get("story", ""))

    STORIES_DIR.mkdir(parents=True, exist_ok=True)
    story_txt_path = STORIES_DIR / f"story_{story_id}.txt"
    story_json_path = STORIES_DIR / f"story_{story_id}.json"

    matched_index = find_coqa_index_by_id(str(story_id), coqa_entries)
    if matched_index is None:
        try:
            matched_index = story_id_to_index(str(story_id), one_based=False)
        except ValueError:
            matched_index = None

    story_txt_path.write_text(story_text, encoding="utf-8")
    save_json(
        {
            "story_id": str(story_id),
            "coqa_index": matched_index,
            "coqa_id": record.get("id"),
            "source": record.get("source"),
            "filename": record.get("filename") or record.get("name"),
            "story": story_text,
        },
        story_json_path,
    )


# ── Per-step runners ──────────────────────────────────────────────────────────

def _branch_subject(node: Any) -> Optional[str]:
    """The entity that actually owns a branch's answer relation.

    A branch resolves the target relation from the *last* node of its
    ``currentPath`` (that node's outgoing target-relation edges become the
    ``FinalAnswer``). That node — not the first hop reached toward it — is the
    real subject the clarification option should name. Falls back to ``None``
    when no usable ``currentPath`` is present, so the caller keeps the old label.
    """
    if not isinstance(node, dict):
        return None
    path = node.get("currentPath")
    if isinstance(path, list) and path:
        last = path[-1]
        if isinstance(last, list) and last and isinstance(last[0], str) and last[0].strip():
            return last[0]
    return None


def _relabel_clarification_options(node: Any) -> Any:
    """Rewrite each clarification option to the true subject of its branch.

    Step 1 labels an option by the *first hop* node reached toward the answer
    (clarify_all_ambiguity multi-hop branches) or by the arbitrary component
    root (the algo.py multi-component splice), not by the entity that owns the
    answer relation. That makes the rendered clarification name the wrong entity
    — e.g. "sisters-in-law" when the writer is James, or "Steven Armento" / "the
    jury" when the person who WORKED_AS is Daniel Enchautegui.

    For every ambiguous node we relabel each option — and its key in the parallel
    ``user`` map — to ``currentPath[-1][0]`` of its branch, then drop duplicate
    branches that now share a subject (first occurrence wins; same subject of the
    same relation yields the same answer, so the dropped branch is redundant).
    The option's second element (edge relation) is preserved, so phrasing-function
    and "@@start" detection on ``clarificationOptions[0][1]`` is unaffected.
    Applied recursively to nested ambiguous branches. Non-ambiguous leaves are
    returned unchanged.
    """
    if not isinstance(node, dict) or node.get("ambiguous") is not True:
        return node

    options = node.get("clarificationOptions")
    user_map = node.get("user")
    if not isinstance(options, list) or not isinstance(user_map, dict):
        return node

    new_options: List[List[str]] = []
    new_user: Dict[str, Any] = {}
    for option in options:
        if not (isinstance(option, list) and len(option) >= 2):
            continue
        old_key, edge_relation = option[0], option[1]
        branch = _relabel_clarification_options(user_map.get(old_key))
        new_label = _branch_subject(branch) or old_key
        if new_label in new_user:
            # Branch collapses to a subject already represented — drop as duplicate.
            continue
        new_user[new_label] = branch
        new_options.append([new_label, edge_relation])

    if new_options:
        node["clarificationOptions"] = new_options
        node["user"] = new_user
    return node


def run_step1(story_id: str, graph: Dict[str, Any], log) -> bool:
    log(f"    Running Step 1 (ambiguity detection) for story {story_id}")
    try:
        result = step1_process_story(graph[story_id], story_id)
        # Correct first-hop / component-root mislabeling: each clarification
        # option is renamed to the entity that actually owns its answer relation,
        # and branches that collapse to the same subject are merged.
        story_map = result.get(story_id, {})
        if isinstance(story_map, dict):
            for rel_name, rel_node in story_map.items():
                story_map[rel_name] = _relabel_clarification_options(rel_node)
        algo_tree_path = ALGO_TREE_DIR / f"algo_ambiguity_tree_{story_id}.json"
        algo_tree_path.parent.mkdir(parents=True, exist_ok=True)
        save_json(result, algo_tree_path)
        relation_count = len(result.get(story_id, {}))
        log(f"    [OK] Step 1 done — {relation_count} ambiguous relation(s) → {algo_tree_path.name}")
        return True
    except Exception as exc:
        log(f"    [FAIL] Step 1 failed: {exc}")
        return False


def _reattach_prior_turns(original_node: Any, cleaned_node: Any) -> None:
    """Copy the relation's shared ``prior_turns`` block onto the cleaned tree.

    Step 3's LLM rewrite only echoes back structural + text fields, so the
    branch-independent ``prior_turns`` block — now stored once on the relation
    root — would be silently dropped without this. Recursively walks ``user``
    maps so a block attached at any level is preserved (in practice only the
    root carries one).
    """
    if not isinstance(original_node, dict) or not isinstance(cleaned_node, dict):
        return
    if "prior_turns" in original_node:
        cleaned_node["prior_turns"] = original_node["prior_turns"]
    orig_users = original_node.get("user") or {}
    clean_users = cleaned_node.get("user") or {}
    for key, orig_child in orig_users.items():
        clean_child = clean_users.get(key)
        if isinstance(clean_child, dict):
            _reattach_prior_turns(orig_child, clean_child)


def _branch_source_from_dialogue(
    dialogue: List[Dict[str, str]],
    prior_turns_count: int = 0,
) -> Optional[str]:
    """Identify the clarification-option source for a Step-2b dialogue branch.

    The ambiguous-turn segment starts at index ``2 * prior_turns_count``.
    Within that segment: turn[0]=initial Q, turn[1]=clarify Q, turn[2]=user reply
    (= the chosen option / branch source), turn[3]=final answer. For
    non-branching (2-turn) dialogues there is no branch source.
    """
    offset = 2 * max(0, int(prior_turns_count or 0))
    branch_idx = offset + 2
    if len(dialogue) > branch_idx and dialogue[branch_idx].get("speaker") == "user":
        return str(dialogue[branch_idx].get("text", "")).strip()
    return None


_PUNCT_TABLE = str.maketrans({c: " " for c in r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""})


def _normalize_turn_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace — for fuzzy turn equality."""
    if not isinstance(text, str):
        return ""
    return " ".join(text.lower().translate(_PUNCT_TABLE).split())


def _ambiguous_suffix_signature(record: Dict[str, Any]) -> tuple:
    """Build a hashable signature for the dialogue suffix starting at the ambiguous turn.

    The first ``2 * prior_turns_count`` turns are prior Q/A pairs prepended by
    Step 2a; the ambiguous turn is the first turn after them. Two records are
    treated as duplicates when this suffix's (speaker, normalized-text) sequence
    matches.
    """
    prior_pairs = int(record.get("prior_turns_count", 0) or 0)
    dialogue = record.get("dialogue") or []
    suffix = dialogue[2 * prior_pairs:]
    return tuple(
        (str(turn.get("speaker", "")), _normalize_turn_text(turn.get("text", "")))
        for turn in suffix
        if isinstance(turn, dict)
    )


def _dedup_by_ambiguous_suffix(
    dialogues: List[Dict[str, Any]],
    log,
) -> List[Dict[str, Any]]:
    """Within each (story_id, target_relation), drop records whose ambiguous-turn
    suffix matches another record's; keep the one with the largest K′.

    Preserves original list order among survivors (first occurrence wins on ties).
    """
    # Group by (story_id, target_relation, suffix_signature)
    groups: Dict[tuple, List[int]] = {}
    for idx, record in enumerate(dialogues):
        key = (
            str(record.get("story_id", "")),
            str(record.get("target_relation", "")),
            _ambiguous_suffix_signature(record),
        )
        groups.setdefault(key, []).append(idx)

    keep_indices: set = set()
    for key, idx_list in groups.items():
        if len(idx_list) == 1:
            keep_indices.add(idx_list[0])
            continue
        # Pick the index with the largest K′ (prior_turns_count); break ties by
        # earliest position to keep output deterministic.
        best_idx = max(
            idx_list,
            key=lambda i: (
                int(dialogues[i].get("prior_turns_count", 0) or 0),
                -i,
            ),
        )
        keep_indices.add(best_idx)
        dropped = [i for i in idx_list if i != best_idx]
        rel = key[1]
        kept_k = dialogues[best_idx].get("prior_turns_count", 0)
        dropped_ks = [dialogues[i].get("prior_turns_count", 0) for i in dropped]
        log(
            f"    [DEDUP] relation '{rel}': merged {len(idx_list)} branches "
            f"with identical ambiguous-turn content — kept K′={kept_k}, "
            f"dropped K′={dropped_ks}"
        )

    return [d for i, d in enumerate(dialogues) if i in keep_indices]


def _prior_turns_name_subject(
    turns: List[Dict[str, str]],
    competing_subjects: Iterable[str],
) -> Optional[str]:
    """Sanity-assertion (structural, no LLM): does any prior turn name a competing subject?

    ``find_shared_context_edges`` guarantees no edge *endpoint* is a competing
    subject, but the LLM sees the whole story and could still volunteer one of
    those names while phrasing a turn. If it does, the opening question is no
    longer ambiguous wrt the prior turns. Returns the first offending subject
    found (so the caller can log + degrade to K=0), else ``None``.

    Matching is case-insensitive and word-boundary anchored so a subject like
    "Al" does not spuriously match inside "also".
    """
    haystack = " ".join(
        str(t.get("text", "")) for t in turns if isinstance(t, dict)
    ).lower()
    if not haystack.strip():
        return None
    for subject in competing_subjects:
        if not isinstance(subject, str) or not subject.strip():
            continue
        if re.search(r"\b" + re.escape(subject.lower()) + r"\b", haystack):
            return subject
    return None


def run_step2a(
    story_id: str,
    graph: Dict[str, Any],
    coqa_path: Path,
    llm_client: Any,
    prior_turns_k: int,
    log,
    stats: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Dict[str, List[Dict[str, str]]]]]:
    """Generate K unambiguous prior turns per ambiguous-branch source.

    Returns ``{relation: {branch_source: [turn, turn, ...]}}`` or ``None`` on failure.
    Returns ``{}`` (empty dict) when ``prior_turns_k == 0`` — caller treats as no-op.

    When ``stats`` is provided it is populated with a ``relations`` map recording,
    per relation, the prior-turn outcome reason: ``ok`` (kept), ``no_neutral_edges``
    or ``name_leak:<subject>`` (degraded to K=0 by Step 2a's structural guards).
    """
    if prior_turns_k <= 0:
        log("    [Step 2a] prior-turns K=0 → skipping (no prior context will be prepended)")
        return {}

    log(f"    Running Step 2a (prior-turn generation, K={prior_turns_k}) for story {story_id}")
    try:
        coqa_entries = load_coqa_entries(coqa_path)
        record = get_coqa_record_for_story_id(str(story_id), coqa_entries, one_based=False)
        story_text = str(record.get("story", ""))

        story_graph = graph[story_id]
        reverse = build_reverse_graph(story_graph)

        algo_tree = load_json(ALGO_TREE_DIR / f"algo_ambiguity_tree_{story_id}.json")
        algo_relations = {
            rel: node for rel, node in algo_tree.get(story_id, {}).items()
            if isinstance(node, dict) and node.get("ambiguous") is True
        }

        prior: Dict[str, Dict[str, List[Dict[str, str]]]] = {}
        for rel_name, node in algo_relations.items():
            branches = list((node.get("user") or {}).keys())
            competing = set(branches)
            prior[rel_name] = {}

            # Branch-INDEPENDENT shared context: one set of prior turns per
            # relation, drawn from edges that name no competing subject, so the
            # opening question stays ambiguous wrt the prior turns. The same
            # turns are assigned to every branch (genuine shared history).
            edges = find_shared_context_edges(
                forward_graph=story_graph,
                reverse_graph=reverse,
                competing_subjects=competing,
                k=prior_turns_k,
                exclude_relation=rel_name,
            )

            shared_turns: List[Dict[str, str]] = []
            reason = "ok"
            if not edges:
                reason = "no_neutral_edges"
                log(
                    f"      [Step 2a] '{rel_name}': no subject-neutral context edges "
                    f"— degrading to K=0 (no prior turns)"
                )
            else:
                log(f"      [Step 2a] '{rel_name}': K′={len(edges)} shared context edge(s)")
                turns, _ = generate_prior_turns_for_relation(llm_client, story_text, edges)
                leaked = _prior_turns_name_subject(turns, competing)
                if leaked is not None:
                    reason = f"name_leak:{leaked}"
                    log(
                        f"      [Step 2a] '{rel_name}': prior turns named competing "
                        f"subject '{leaked}' — sanity check failed, degrading to K=0"
                    )
                else:
                    shared_turns = turns

            for branch_source in branches:
                prior[rel_name][branch_source] = list(shared_turns)

            if stats is not None:
                stats.setdefault("relations", {})[rel_name] = {"reason": reason}

        log(f"    [OK] Step 2a done — prior turns generated for {len(prior)} relation(s)")
        return prior
    except Exception as exc:
        log(f"    [FAIL] Step 2a failed: {exc}")
        return None


def run_step2b(
    story_id: str,
    graph: Dict[str, Any],
    coqa_path: Path,
    llm_client: Any,
    prior_turns_by_relation: Dict[str, Dict[str, List[Dict[str, str]]]],
    prior_turns_k: int,
    log,
    stats: Optional[Dict[str, Any]] = None,
) -> bool:
    """Generate the ambiguity-and-clarification dialogues, prepend prior turns, save.

    When ``stats`` is provided it is finalized here: per-relation ``k_prime`` and
    ``status`` (``kept`` / ``degraded`` / ``dropped``) are recorded from what was
    actually written, the judge marks ``reason="judge_resolved"`` on relations it
    strips, and top-level ``requested_k`` / ``kept`` / ``degraded`` counts are set.
    """
    log(f"    Running Step 2b (ambiguity dialogue generation) for story {story_id}")
    try:
        coqa_entries = load_coqa_entries(coqa_path)
        record = get_coqa_record_for_story_id(str(story_id), coqa_entries, one_based=False)
        story_text = str(record.get("story", ""))

        algo_tree_path = ALGO_TREE_DIR / f"algo_ambiguity_tree_{story_id}.json"
        ambiguity_tree = load_json(algo_tree_path)

        algo_relations = ambiguity_tree.get(story_id, {})

        # Drop relations whose root is already non-ambiguous — Step 1's collapser can
        # produce single-leaf "non-ambiguous" entries that would otherwise burn LLM
        # tokens in Step 2/3 only to emit an N/A final answer.
        ambiguous_only = {
            rel_name: node
            for rel_name, node in algo_relations.items()
            if isinstance(node, dict) and node.get("ambiguous") is True
        }
        dropped = [rel for rel in algo_relations if rel not in ambiguous_only]
        if dropped:
            log(
                f"    [TRIM] Dropping {len(dropped)} non-ambiguous relation(s) "
                f"with no clarification value: {dropped}"
            )
        ambiguity_tree = {story_id: ambiguous_only}
        algo_relations = ambiguous_only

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
            # Make the answer-aware opening question prior-turn-aware so its
            # referring expression can't be captured by a prior-turn entity
            # (the distractor-capture failure the judge below also backstops).
            prior_turns_by_relation=prior_turns_by_relation,
        )

        ordered_tree = result["ordered_tree"]
        dialogues = result["dialogues"]

        flagged_unambiguous = result.get("flagged_unambiguous") or []
        if flagged_unambiguous:
            log(
                f"    [TRIM] Dropped {len(flagged_unambiguous)} not-genuinely-ambiguous "
                f"relation(s) (same answer across all branches): {flagged_unambiguous}"
            )

        # Semantic judge (one LLM call per relation that has prior turns): do the
        # shared prior turns *contextually* resolve the opening ambiguity? The
        # Step-2a structural guard only catches a prior turn that NAMES a competing
        # subject; the judge also catches INDIRECT resolution — a prior turn that
        # lets a reader infer one subject without naming it (e.g. "the man from
        # Panama" ⇒ Pedro). On a "resolved" verdict we strip the relation's prior
        # turns (degrade to K=0), so the turn stays a genuine turn-0 ambiguity
        # rather than a context-answerable one. Conservative: keeps on any failure.
        # Dialogues are still pre-prepend here, so turns[0] is the opening question.
        keep_prior_by_relation: Dict[str, bool] = {}
        for record_d in dialogues:
            rel = record_d.get("target_relation")
            if rel in keep_prior_by_relation:
                continue
            turns = record_d.get("dialogue") or []
            branch_source = _branch_source_from_dialogue(turns)
            prior_turns = (
                prior_turns_by_relation.get(rel, {}).get(branch_source, [])
                if branch_source is not None else []
            )
            if not prior_turns:
                keep_prior_by_relation[rel] = True
                continue
            opening_q = ""
            if turns and turns[0].get("speaker") == "user":
                opening_q = str(turns[0].get("text", ""))
            competing = set(prior_turns_by_relation.get(rel, {}).keys())
            still_ambiguous, reason = judge_contextual_ambiguity(
                llm_client, story_text, prior_turns, opening_q, competing,
            )
            keep_prior_by_relation[rel] = still_ambiguous
            if not still_ambiguous:
                log(
                    f"    [Step 2b] relation '{rel}': prior turns contextually "
                    f"resolve the ambiguity ({reason}) — stripping prior turns (K=0)"
                )
                if stats is not None:
                    stats.setdefault("relations", {}).setdefault(rel, {})["reason"] = "judge_resolved"

        # Prepend prior turns per branch and stamp K onto every record.
        for record_d in dialogues:
            rel = record_d.get("target_relation")
            turns = record_d.get("dialogue") or []
            branch_source = _branch_source_from_dialogue(turns)
            prior_turns: List[Dict[str, str]] = []
            if branch_source is not None and keep_prior_by_relation.get(rel, True):
                prior_turns = (
                    prior_turns_by_relation.get(rel, {}).get(branch_source, [])
                )
            record_d["prior_turns_k"] = prior_turns_k
            record_d["prior_turns_count"] = len(prior_turns) // 2  # K′ in edges
            if prior_turns:
                record_d["dialogue"] = list(prior_turns) + list(turns)

        # Also annotate the ordered tree so the visualizer can show prior turns.
        # Prior turns are branch-INDEPENDENT, so store ONE shared block on the
        # relation root rather than duplicating it onto every branch. The flat
        # postprocessed/collapsed datasets re-source this single block per branch
        # downstream. The tree is keyed as: tree[story_id][rel].
        story_relations = ordered_tree.get(story_id, {}) if isinstance(ordered_tree, dict) else {}
        for rel_name, branch_map in prior_turns_by_relation.items():
            if not keep_prior_by_relation.get(rel_name, True):
                continue  # judge said prior turns resolve the ambiguity — don't show them
            rel_node = story_relations.get(rel_name)
            if not isinstance(rel_node, dict):
                continue
            shared = next((t for t in branch_map.values() if t), None)
            if shared:
                rel_node["prior_turns"] = list(shared)

        # Dedup by ambiguous-turn-onward content within each (story, relation).
        #
        # Two records of the same relation are duplicates iff their dialogue
        # suffix starting at the ambiguous turn is semantically identical
        # (compared via normalized text — lowercase, collapsed whitespace,
        # punctuation stripped). When duplicates exist, keep the record with
        # the largest K′ (most prior context); drop the rest. K′=0 records
        # whose suffix matches a K′>0 sibling are dropped in favor of the
        # context-bearing version. K′=0 records with no matching K′>0 sibling
        # survive untouched (otherwise relations would vanish for stories whose
        # graph offers no ancestor context anywhere).
        #
        # After dedup, drop entire relations left with <2 branches — a
        # single-option clarification is not a genuine ambiguity.
        before_filter = len(dialogues)
        dialogues = _dedup_by_ambiguous_suffix(dialogues, log)
        dropped_dups = before_filter - len(dialogues)

        branch_count_per_rel: Dict[str, int] = {}
        for d in dialogues:
            rel = d.get("target_relation")
            branch_count_per_rel[rel] = branch_count_per_rel.get(rel, 0) + 1
        degenerate_rels = {
            rel for rel, count in branch_count_per_rel.items() if count < 2
        }
        if degenerate_rels:
            dialogues = [d for d in dialogues if d.get("target_relation") not in degenerate_rels]
            log(
                f"    [TRIM] Dropping {len(degenerate_rels)} relation(s) left with <2 branches "
                f"after dedup: {sorted(degenerate_rels)}"
            )
        if dropped_dups:
            log(
                f"    [TRIM] Dropped {dropped_dups} duplicate dialogue record(s) "
                f"(same ambiguous-turn content; kept largest-K′ variant per group)"
            )

        # Drop entire relations that the dedup degenerated to <2 branches.
        # We intentionally do NOT prune individual tree branches based on
        # dialogue contents — the LLM-generated user-reply text often differs
        # slightly from the tree's branch key (e.g. "MCA Inc" vs "MCA Inc."),
        # and the dedup already operates at the dialogue level, so pruning the
        # tree by string-matching dialogue replies to branch keys was deleting
        # legitimate branches.
        for rel_name in list(story_relations.keys()):
            if rel_name in degenerate_rels:
                del story_relations[rel_name]

        # Finalize prior-turn stats from what actually got written. k_prime is the
        # largest prior_turns_count among a relation's surviving records; status is
        # kept (K′>0), degraded (K′=0 but relation survived), or dropped (relation
        # gone after dedup/<2-branch trim). Reasons set by Step 2a / the judge are
        # preserved; a degraded relation with no recorded reason is annotated.
        if stats is not None:
            relations_stats: Dict[str, Any] = stats.setdefault("relations", {})
            final_kp: Dict[str, int] = {}
            for d in dialogues:
                r = d.get("target_relation")
                final_kp[r] = max(final_kp.get(r, 0), int(d.get("prior_turns_count", 0) or 0))
            kept = degraded = 0
            for r, kp in final_kp.items():
                rs = relations_stats.setdefault(r, {"reason": "ok"})
                rs["k_prime"] = kp
                if kp > 0:
                    rs["status"] = "kept"
                    kept += 1
                else:
                    rs["status"] = "degraded"
                    if rs.get("reason") in (None, "ok"):
                        rs["reason"] = "no_branch_source_or_empty"
                    degraded += 1
            for r, rs in relations_stats.items():
                if r not in final_kp:
                    rs["status"] = "dropped"
                    rs.setdefault("k_prime", 0)
            stats["requested_k"] = prior_turns_k
            stats["kept"] = kept
            stats["degraded"] = degraded
            log(
                f"    [Step 2b] prior-turn outcomes — kept K≥1: {kept}, "
                f"degraded to K=0: {degraded} (requested K={prior_turns_k})"
            )

        CONVERSATIONAL_TREES_DIR.mkdir(parents=True, exist_ok=True)
        CONVERSATIONAL_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        TREE_VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)

        save_json(ordered_tree, CONVERSATIONAL_TREES_DIR / f"conversational_dataset_ambiguity_tree_{story_id}.json")
        save_json(dialogues, CONVERSATIONAL_DATASETS_DIR / f"conversational_dataset_{story_id}.json")
        write_visualization(ordered_tree, TREE_VISUALIZATIONS_DIR / f"conversational_dataset_tree_visualization_{story_id}.txt")

        log(f"    [OK] Step 2b done — {len(dialogues)} dialogues generated (K={prior_turns_k})")
        return True
    except Exception as exc:
        log(f"    [FAIL] Step 2b failed: {exc}")
        return False


def run_step3(
    story_id: str,
    llm_client: Any,
    coqa_path: Path,
    log,
) -> bool:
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
                cleaned_node = postprocess_relation(llm_client, story_text, relation_name, original_node, relation_viz)
                _reattach_prior_turns(original_node, cleaned_node)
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
    llm_client: Any,
    coqa_path: Path,
    log,
) -> bool:
    log(f"    Running Step 4 (false-positive collapse) for story {story_id}")
    try:
        result = step4_process_story(story_id=story_id, model=llm_client, coqa_path=coqa_path)
        log(f"    [OK] Step 4 done — {result.get('collapses', 0)} node(s) collapsed")
        return True
    except Exception as exc:
        log(f"    [FAIL] Step 4 failed: {exc}")
        return False


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the full KG ambiguity clarification pipeline v2 (Steps 1-4). "
                    "Supports Gemini → GROQ → OpenRouter LLM backend priority chain."
    )
    parser.add_argument("--graph", type=str, default=str(DEFAULT_GRAPH_PATH))
    parser.add_argument("--story-ids", type=str, default=None, help="Comma-separated story IDs (default: all)")
    parser.add_argument("--coqa-path", type=Path, default=DEFAULT_COQA_PATH)

    # Gemini
    parser.add_argument("--gemini-api-key", type=str, default=None)
    parser.add_argument("--model-flash", type=str, default=DEFAULT_GEMINI_FLASH_MODEL, help="Gemini Flash model for Step 2")
    parser.add_argument("--model-pro", type=str, default=DEFAULT_GEMINI_PRO_MODEL, help="Gemini Pro model for Steps 3-4")

    # GROQ
    parser.add_argument("--groq-api-key", type=str, default=None)
    parser.add_argument("--groq-model", type=str, default=None)

    # OpenRouter (new in v2)
    parser.add_argument("--openrouter-api-key", type=str, default=None, help="OpenRouter API key")
    parser.add_argument("--openrouter-model", type=str, default=None, help="OpenRouter model override")
    parser.add_argument(
        "--openrouter-provider",
        type=str,
        default=None,
        help=(
            "Pin OpenRouter to a specific upstream provider, e.g. 'DeepSeek'. "
            "Comma-separated to allow more than one (e.g. 'DeepSeek,Together'). "
            "When set, requests route ONLY to the named provider(s) with fallbacks "
            "disabled, and Gemini/GROQ are skipped entirely. Provider names must match "
            "OpenRouter's (see https://openrouter.ai/docs/features/provider-routing)."
        ),
    )

    # Unified model shorthand: --model openrouter/<model> routes to OpenRouter automatically.
    # Takes precedence over --openrouter-model when both are supplied.
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Shorthand model selector. Prefix with 'openrouter/' to route to OpenRouter "
            "(e.g. --model openrouter/nvidia/nemotron-3-super-120b-a12b:free). "
            "Overrides --openrouter-model when both are given."
        ),
    )

    parser.add_argument("--dotenv-path", type=str, default=None)
    parser.add_argument(
        "--prior-turns",
        type=int,
        default=2,
        help="K = number of unambiguous Q/A turns prepended before the ambiguous turn "
             "(default: 2, matching Abg-CoQA's 2-turn-history protocol). K=0 keeps the "
             "ambiguous turn at position 0 (legacy behavior).",
    )
    parser.add_argument("--skip-step1", action="store_true")
    parser.add_argument("--skip-step2", action="store_true")
    parser.add_argument("--skip-step3", action="store_true")
    parser.add_argument("--skip-step4", action="store_true")
    args = parser.parse_args()

    # Resolve --model shorthand before any credential logic runs.
    # --model openrouter/<id> → override openrouter_model and mark OpenRouter explicit.
    if args.model is not None:
        if args.model.startswith("openrouter/"):
            # Strip the "openrouter/" routing prefix to get the bare model ID.
            bare_model = args.model[len("openrouter/"):]
            args.openrouter_model = bare_model
            # Treat as explicit so GROQ placeholders in .env are skipped.
            args._openrouter_from_model_flag = True
        else:
            parser.error(
                f"--model value '{args.model}' is not recognised. "
                "Currently only 'openrouter/<model-id>' is supported via --model. "
                "Use --model-flash / --model-pro for Gemini, or --groq-model for GROQ."
            )
    else:
        args._openrouter_from_model_flag = False

    ensure_output_dirs()
    PIPELINE_LOGS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = PIPELINE_LOGS_DIR / f"kg_pipeline_v2_{timestamp}.txt"
    summary_path = PIPELINE_LOGS_DIR / f"kg_pipeline_v2_summary_{timestamp}.json"
    log_file = open(log_path, "w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    graph_path = Path(args.graph).resolve()
    log("=" * 70)
    log("  KG PIPELINE v2 STARTED")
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

    # ── Resolve credentials ───────────────────────────────────────────────────
    log("[Setup] Resolving LLM backend configuration")

    gemini_api_key: Optional[str] = None
    try:
        gemini_api_key = resolve_gemini_api_key(args.gemini_api_key, args.dotenv_path)
        log("[Setup] Gemini API key configured")
    except ValueError as exc:
        log(f"[Setup] Gemini unavailable: {exc}")

    groq_api_keys: List[str] = []
    groq_models: List[str] = []
    try:
        groq_api_keys = resolve_groq_api_keys(args.groq_api_key, args.dotenv_path)
        groq_models = resolve_groq_model_candidates(args.groq_model, args.dotenv_path)
        log(f"[Setup] GROQ fallback keys : {len(groq_api_keys)}")
        log(f"[Setup] GROQ fallback models: {groq_models}")
    except ValueError as exc:
        log(f"[Setup] GROQ fallback disabled: {exc}")

    openrouter_api_keys: List[str] = []
    openrouter_models: List[str] = []
    try:
        openrouter_api_keys = resolve_openrouter_api_keys(args.openrouter_api_key, args.dotenv_path)
        openrouter_models = resolve_openrouter_model_candidates(args.openrouter_model, args.dotenv_path)
        log(f"[Setup] OpenRouter keys  : {len(openrouter_api_keys)}")
        log(f"[Setup] OpenRouter models: {openrouter_models}")
    except ValueError as exc:
        log(f"[Setup] OpenRouter disabled: {exc}")

    openrouter_providers = [
        p.strip() for p in (args.openrouter_provider or "").split(",") if p.strip()
    ]

    # Pinning a provider implies OpenRouter-only routing (no Gemini/GROQ fallback),
    # so treat it as an explicit OpenRouter request.
    openrouter_explicit = (
        bool(args.openrouter_api_key)
        or args._openrouter_from_model_flag
        or bool(openrouter_providers)
    )

    if openrouter_providers:
        log(f"[Setup] OpenRouter provider pinned → {openrouter_providers} (Gemini/GROQ skipped)")
    if args._openrouter_from_model_flag:
        log(f"[Setup] --model shorthand → OpenRouter model '{args.openrouter_model}' (both Step 2 and Step 3/4)")
    log(f"[Setup] Configuring Step 2 client  : {args.model_flash}")
    step2_llm_client = _build_client(
        gemini_api_key=gemini_api_key,
        gemini_model_name=args.model_flash,
        groq_api_keys=groq_api_keys,
        groq_models=groq_models,
        openrouter_api_keys=openrouter_api_keys,
        openrouter_models=openrouter_models,
        verbose=True,
        openrouter_explicit=openrouter_explicit,
        openrouter_providers=openrouter_providers,
    )

    log(f"[Setup] Configuring Step 3/4 client: {args.model_pro}")
    step34_llm_client = _build_client(
        gemini_api_key=gemini_api_key,
        gemini_model_name=args.model_pro,
        groq_api_keys=groq_api_keys,
        groq_models=groq_models,
        openrouter_api_keys=openrouter_api_keys,
        openrouter_models=openrouter_models,
        verbose=True,
        openrouter_explicit=openrouter_explicit,
        openrouter_providers=openrouter_providers,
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

        # ── Step 1: Ambiguity detection ───────────────────────────────────────
        if _step1_done(story_id):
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

        # ── Step 2: Dialogue generation (2a prior turns + 2b ambiguity) ───────
        if _step2_done(story_id, args.prior_turns):
            log(
                f"\n  [2/5] SKIPPED (conversational tree already exists at K={args.prior_turns} "
                f"for story {story_id})"
            )
            story_result["steps"]["step2"] = "skipped-existing"
        elif args.skip_step2:
            log(f"\n  [2/5] SKIPPED (--skip-step2 set)")
            story_result["steps"]["step2"] = "skipped"
        else:
            log(
                f"\n  [2/5] Step 2: Dialogue generation for story {story_id} "
                f"(prior-turns K={args.prior_turns})"
            )
            prior_turns_stats: Dict[str, Any] = {}
            prior_turns_by_relation = run_step2a(
                story_id=story_id,
                graph=graph_data,
                coqa_path=args.coqa_path,
                llm_client=step2_llm_client,
                prior_turns_k=args.prior_turns,
                log=log,
                stats=prior_turns_stats,
            )
            if prior_turns_by_relation is None:
                story_result["steps"]["step2"] = "failed"
                story_result["success"] = False
                log(f"\n  [WARN] Step 2a failed — skipping Steps 2b/3/4 for story {story_id}")
                summary[story_id] = story_result
                continue

            ok = run_step2b(
                story_id=story_id,
                graph=graph_data,
                coqa_path=args.coqa_path,
                llm_client=step2_llm_client,
                prior_turns_by_relation=prior_turns_by_relation,
                prior_turns_k=args.prior_turns,
                log=log,
                stats=prior_turns_stats,
            )
            story_result["prior_turns"] = prior_turns_stats
            story_result["steps"]["step2"] = "ok" if ok else "failed"
            if not ok:
                story_result["success"] = False
                log(f"\n  [WARN] Step 2 failed — skipping Steps 3-4 for story {story_id}")
                summary[story_id] = story_result
                continue

        # ── Step 3: Post-processing ───────────────────────────────────────────
        if _step3_done(story_id):
            log(f"\n  [3/5] SKIPPED (post-processed outputs already exist for story {story_id})")
            story_result["steps"]["step3"] = "skipped-existing"
        elif args.skip_step3:
            log(f"\n  [3/5] SKIPPED (--skip-step3 set)")
            story_result["steps"]["step3"] = "skipped"
        else:
            log(f"\n  [3/5] Step 3: Post-processing for story {story_id}")
            ok = run_step3(
                story_id=story_id,
                llm_client=step34_llm_client,
                coqa_path=args.coqa_path,
                log=log,
            )
            story_result["steps"]["step3"] = "ok" if ok else "failed"
            if not ok:
                log(f"\n  [WARN] Step 3 failed — continuing to Step 4 anyway")
                story_result["success"] = False

        # ── Step 4: False-positive collapse ───────────────────────────────────
        if _step4_done(story_id):
            log(f"\n  [4/5] SKIPPED (collapsed tree already exists for story {story_id})")
            story_result["steps"]["step4"] = "skipped-existing"
        elif args.skip_step4:
            log(f"\n  [4/5] SKIPPED (--skip-step4 set)")
            story_result["steps"]["step4"] = "skipped"
        else:
            log(f"\n  [4/5] Step 4: False-positive collapse for story {story_id}")
            ok = run_step4(
                story_id=story_id,
                llm_client=step34_llm_client,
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

    # ── Final summary ─────────────────────────────────────────────────────────
    total_elapsed = time.time() - pipeline_start
    ok_stories = [s for s, v in summary.items() if v["success"]]
    failed_stories = [s for s, v in summary.items() if not v["success"]]

    # Corpus-level prior-turn tally (logged only; per-story detail is in the JSON
    # under each story's "prior_turns" key).
    total_kept = sum(int(v.get("prior_turns", {}).get("kept", 0)) for v in summary.values())
    total_degraded = sum(int(v.get("prior_turns", {}).get("degraded", 0)) for v in summary.values())
    degrade_reasons: Dict[str, int] = {}
    for v in summary.values():
        for rs in v.get("prior_turns", {}).get("relations", {}).values():
            if rs.get("status") == "degraded":
                key = str(rs.get("reason", "unknown")).split(":", 1)[0]
                degrade_reasons[key] = degrade_reasons.get(key, 0) + 1

    save_json(summary, summary_path)

    log("\n" + "=" * 70)
    log("  KG PIPELINE v2 COMPLETE")
    log(f"  Total time  : {total_elapsed:.1f}s ({total_elapsed / 60:.1f} min)")
    log(f"  Successful  : {len(ok_stories)} stories — {ok_stories}")
    log(f"  Failed      : {len(failed_stories)} stories — {failed_stories}")
    log(f"  Prior turns : kept K≥1: {total_kept}, degraded to K=0: {total_degraded}")
    if degrade_reasons:
        log(f"  Degrade why : {degrade_reasons}")
    log(f"  Log         : {log_path}")
    log(f"  Summary     : {summary_path}")
    log("=" * 70)

    log_file.close()


if __name__ == "__main__":
    main()
