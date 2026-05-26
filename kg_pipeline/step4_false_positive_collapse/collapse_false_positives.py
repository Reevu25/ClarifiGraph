"""
Step 4: False-positive ambiguity detection and collapse.

A node is a "false positive" when the clarification options are not truly
distinct alternatives — e.g., "Centerville" vs "Our Lady of Victory Church"
(the church IS IN Centerville) — one is a container/parent of the other.

This script:
  1. Loads the postprocessed ambiguity tree JSON
  2. Walks every ambiguous node (bottom-up)
  3. Uses Gemini to judge if the clarification is a true or false positive
  4. For false positives: collapses the node (ambiguous→false, merge answers)
  5. Saves the collapsed tree + regenerates visualization + dataset

Usage (as module):
  python -m ambiguity_clarification_pipeline.kg_pipeline.step4_false_positive_collapse.collapse_false_positives --story-id 5238
  python -m ambiguity_clarification_pipeline.kg_pipeline.step4_false_positive_collapse.collapse_false_positives --story-ids 5238,2006,2278
"""

import argparse
import json
import re
import sys
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from ...config import (
    DEFAULT_COQA_PATH,
    DEFAULT_GEMINI_PRO_MODEL,
    POSTPROCESSED_TREES_DIR,
    COLLAPSED_TREES_DIR,
    COLLAPSED_DATASETS_DIR,
    COLLAPSED_VIZ_DIR,
)
from ...shared.env_utils import (
    resolve_gemini_api_key,
    resolve_groq_api_keys,
    resolve_groq_model_candidates,
)
from ...shared.gemini_client import build_gemini_groq_fallback_client, gemini_llm_call
from ...shared.json_utils import load_json, save_json


_LLM_CALL_COUNT = 0


def parse_story_ids(story_id: Optional[str], story_ids: Optional[str]) -> List[str]:
    parsed: List[str] = []

    if story_id:
        parsed.append(str(story_id).strip())

    if story_ids:
        parsed.extend([sid.strip() for sid in str(story_ids).split(",") if sid.strip()])

    deduped: List[str] = []
    seen: set = set()
    for sid in parsed:
        if sid not in seen:
            seen.add(sid)
            deduped.append(sid)
    return deduped


def load_story_text(story_id: str, coqa_path: Path) -> str:
    data = load_json(coqa_path)
    entries = data["data"]
    index = int(story_id)
    if index < 0 or index >= len(entries):
        raise IndexError(f"Story ID {story_id} out of CoQA bounds (0-{len(entries)-1})")
    return entries[index]["story"]


def llm_call(model: Any, prompt: str, label: str = "") -> str:
    global _LLM_CALL_COUNT
    _LLM_CALL_COUNT += 1
    return gemini_llm_call(model, prompt, label=f"[{_LLM_CALL_COUNT}] {label}", verbose=True)


# ── False-positive detection prompt ──────────────────────────────────────────

FALSE_POSITIVE_PROMPT = """You are an expert at detecting FALSE POSITIVE ambiguity in conversational clarification trees.

## STORY CONTEXT
{story}

## TASK
I have a clarification node in a conversation tree. The system asks the user to choose between these options:

CLARIFICATION QUESTION: "{clarification_question}"

OPTIONS:
{options_text}

ANSWERS FOR EACH OPTION:
{answers_text}

## YOUR JUDGMENT — BE VERY STRICT

Determine if this clarification is a TRUE ambiguity or a FALSE POSITIVE.

A FALSE POSITIVE is ONLY when the options refer to the EXACT SAME entity/fact/event at different levels of SPATIAL or PHYSICAL granularity: Some examples include:
- A TOWN vs a BUILDING located in that town (e.g., "Kolkata" vs "Victoria Memorial in Kolkata")
- A COUNTRY vs a CITY in that country
- A GENERAL LOCATION vs a SPECIFIC ADDRESS within it
- AN EVENT which is PART OF A LARGER EVENT (e.g., "the winning moment" vs "the celebration about it")
- The key test: one option PHYSICALLY CONTAINS the other, and both describe the same underlying thing

EVERYTHING ELSE IS TRUE AMBIGUITY. Specifically, these are NOT false positives:
- Two DIFFERENT PEOPLE, even if they are family (e.g., "John Smith" vs "Rob Morris" — different people)
- Two DIFFERENT PEOPLE who are siblings (e.g., "John Smith" vs "James Smith" — different people with different facts)
- Two DIFFERENT EVENTS, even if related (e.g., "the death" vs "the funeral")
- Two different ROLES or FACTS about related entities
- Options where the ANSWERS are meaningfully different (different facts, different names, etc.)

THE CRITICAL TEST: Would replacing BOTH options with a single answer LOSE meaningful information that the user specifically asked about? If YES → TRUE AMBIGUITY. If NO (because one answer is just a more specific version of the other) → FALSE POSITIVE.

IMPORTANT: When in doubt, ALWAYS choose TRUE_AMBIGUITY. Only mark FALSE_POSITIVE when you are ABSOLUTELY CERTAIN one option literally contains/encompasses the other spatially or hierarchically.

Return ONLY this JSON:
```json
{{
    "verdict": "TRUE_AMBIGUITY" or "FALSE_POSITIVE",
    "reason": "one sentence explanation",
    "merged_answer": "if FALSE_POSITIVE, write a single comprehensive answer combining info from all options. If TRUE_AMBIGUITY, leave empty string."
}}
```
"""


def check_false_positive(
    model: Any,
    story_text: str,
    node: Dict[str, Any],
    relation_name: str,
) -> Dict[str, Any]:
    cq = node.get("clarification_question", "")
    options = node.get("clarification_options", [])
    user_branches = node.get("user", {})

    options_text = ""
    for i, opt in enumerate(options):
        entity = opt[0] if isinstance(opt, list) and len(opt) > 0 else str(opt)
        options_text += f"  {i+1}. {entity}\n"

    answers_text = ""
    for key, branch in user_branches.items():
        fa_text = branch.get("final_answer_text", "")
        if branch.get("ambiguous"):
            fa_text = f"[Further clarification needed — has {len(branch.get('user', {}))} sub-options]"
        answers_text += f"  Option '{key}': {fa_text}\n"

    prompt = FALSE_POSITIVE_PROMPT.format(
        story=story_text,
        clarification_question=cq,
        options_text=options_text,
        answers_text=answers_text,
    )

    response_text = llm_call(
        model,
        prompt,
        label=f"Check false-positive for '{relation_name}' → '{cq[:60]}...'",
    )

    try:
        fenced = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.IGNORECASE | re.DOTALL)
        blocks = fenced.findall(response_text)
        if blocks:
            result = json.loads(blocks[0])
        else:
            start = response_text.find("{")
            end = response_text.rfind("}")
            if start != -1 and end != -1:
                result = json.loads(response_text[start:end+1])
            else:
                raise ValueError("No JSON found")
        return result
    except (json.JSONDecodeError, ValueError):
        print(f"      ⚠️ Could not parse LLM response, treating as TRUE_AMBIGUITY", flush=True)
        return {"verdict": "TRUE_AMBIGUITY", "reason": "Parse failure", "merged_answer": ""}


# ── Collapse logic ────────────────────────────────────────────────────────────

def _collect_all_final_answers(node: Dict[str, Any]) -> List[list]:
    answers = []
    if "FinalAnswer" in node:
        for fa in node["FinalAnswer"]:
            if fa not in answers:
                answers.append(fa)
    for child in node.get("user", {}).values():
        for fa in _collect_all_final_answers(child):
            if fa not in answers:
                answers.append(fa)
    return answers


def collapse_node(node: Dict[str, Any], merged_answer: str) -> Dict[str, Any]:
    collapsed = {}

    if "user_reply" in node:
        collapsed["user_reply"] = node["user_reply"]

    if "initial_question" in node:
        collapsed["initial_question"] = node["initial_question"]

    collapsed["ambiguous"] = False
    collapsed["final_answer_text"] = merged_answer

    all_answers = _collect_all_final_answers(node)
    collapsed["FinalAnswer"] = all_answers

    return collapsed


def walk_and_collapse(
    node: Dict[str, Any],
    model: Any,
    story_text: str,
    relation_name: str,
    path: str = "root",
) -> Dict[str, Any]:
    """Recursively walk the tree and collapse false-positive ambiguity nodes."""
    if not node.get("ambiguous"):
        return node

    user_branches = node.get("user", {})

    if user_branches:
        new_user = {}
        for key, child in user_branches.items():
            new_user[key] = walk_and_collapse(child, model, story_text, relation_name, f"{path} → {key}")
        node = {**node, "user": new_user}
        user_branches = new_user

    all_children_resolved = all(
        not child.get("ambiguous", False)
        for child in user_branches.values()
    )

    if not all_children_resolved:
        return node

    print(f"\n    Checking node at '{path}':", flush=True)
    print(f"      Clarification: \"{node.get('clarification_question', '')[:80]}\"", flush=True)
    print(f"      Options: {[opt[0] if isinstance(opt, list) else opt for opt in node.get('clarification_options', [])]}", flush=True)

    result = check_false_positive(model, story_text, node, relation_name)
    verdict = result.get("verdict", "TRUE_AMBIGUITY")
    reason = result.get("reason", "")
    merged_answer = result.get("merged_answer", "")

    if verdict == "FALSE_POSITIVE" and merged_answer:
        print(f"      ✂️  FALSE POSITIVE detected!", flush=True)
        print(f"      Reason: {reason}", flush=True)
        print(f"      Merged answer: \"{merged_answer[:100]}...\"", flush=True)
        return collapse_node(node, merged_answer)
    else:
        print(f"      ✅ TRUE AMBIGUITY — keeping as-is", flush=True)
        print(f"      Reason: {reason}", flush=True)
        return node


# ── Visualization ─────────────────────────────────────────────────────────────

def generate_relation_viz(relation_name: str, node: Dict[str, Any]) -> str:
    lines: List[str] = []

    def _render(n: Dict, prefix: str, is_last: bool, is_root: bool) -> None:
        connector = "└── " if is_last else "├── "
        child_prefix = "    " if is_last else "│   "

        if is_root:
            iq = n.get("initial_question", "N/A")
            lines.append(f'{prefix}└── ❓ Initial Q: "{iq}"')
            cq = n.get("clarification_question", "")
            if cq:
                lines.append(f'{prefix}    └── ❓ Clarification: "{cq}"')
            if "user" in n:
                keys = list(n["user"].keys())
                for i, key in enumerate(keys):
                    _render(n["user"][key], prefix + "        ", i == len(keys) - 1, False)
            elif n.get("ambiguous") is False:
                fa_text = n.get("final_answer_text", "N/A")
                lines.append(f'{prefix}    └── ✅ FINAL: "{fa_text}"')
            return

        user_reply = n.get("user_reply", "UNKNOWN")
        lines.append(f'{prefix}{connector}🗣️ Reply: "{user_reply}"')
        content_prefix = prefix + child_prefix

        if n.get("ambiguous"):
            cq = n.get("clarification_question", "N/A")
            lines.append(f'{content_prefix}└── ❓ Clarification: "{cq}"')
            if "user" in n:
                keys = list(n["user"].keys())
                for i, key in enumerate(keys):
                    _render(n["user"][key], content_prefix + "    ", i == len(keys) - 1, False)
        else:
            fa_text = n.get("final_answer_text", "N/A")
            lines.append(f'{content_prefix}└── ✅ FINAL: "{fa_text}"')

    lines.append(f"└── {relation_name}")
    _render(node, "    ", True, True)
    return "\n".join(lines)


def generate_full_visualization(story_id: str, tree_data: Dict[str, Any]) -> str:
    story_tree = tree_data.get(story_id, tree_data)
    lines = [f"root: {story_id}"]
    for relation_name, relation_node in story_tree.items():
        lines.append(generate_relation_viz(relation_name, relation_node))
        lines.append("")
    return "\n".join(lines) + "\n"


# ── Dialogue regeneration ─────────────────────────────────────────────────────

def tree_to_dialogues(
    story_id: str,
    relation_name: str,
    node: Dict[str, Any],
    history: Optional[List[Dict]] = None,
) -> List[List[Dict]]:
    if history is None:
        history = []

    dialogues = []
    iq = node.get("initial_question", "")
    if iq and not history:
        history = [{"speaker": "user", "text": iq}]

    cq = node.get("clarification_question", "")
    if cq:
        current = history + [{"speaker": "assistant", "text": cq}]
    else:
        current = history[:]

    if node.get("ambiguous") is False:
        fa_text = node.get("final_answer_text", "")
        if fa_text:
            current = current + [{"speaker": "assistant", "text": fa_text}]
        dialogues.append(current)
        return dialogues

    for key, child in node.get("user", {}).items():
        reply = child.get("user_reply", key)
        child_history = current + [{"speaker": "user", "text": reply}]
        dialogues.extend(tree_to_dialogues(story_id, relation_name, child, child_history))

    return dialogues


# ── Per-story processing ──────────────────────────────────────────────────────

def process_story(
    story_id: str,
    model: Any,
    coqa_path: Path,
) -> Dict[str, Any]:
    print(f"\n{'='*60}", flush=True)
    print(f"Processing story: {story_id}", flush=True)
    print(f"{'='*60}", flush=True)

    input_path = POSTPROCESSED_TREES_DIR / f"postprocessed_ambiguity_tree_{story_id}.json"
    if not input_path.exists():
        raise FileNotFoundError(f"Postprocessed tree not found: {input_path}")

    output_tree_path = COLLAPSED_TREES_DIR / f"collapsed_ambiguity_tree_{story_id}.json"
    output_viz_path = COLLAPSED_VIZ_DIR / f"collapsed_tree_visualization_{story_id}.txt"
    output_dataset_path = COLLAPSED_DATASETS_DIR / f"collapsed_dataset_{story_id}.json"

    print(f"Loading story and postprocessed tree", flush=True)
    story_text = load_story_text(story_id, coqa_path)
    tree_data = load_json(input_path)
    print(f"Story length: {len(story_text)} chars", flush=True)

    story_tree = tree_data.get(story_id, tree_data)
    relations = list(story_tree.keys())
    print(f"Relations: {relations}", flush=True)

    print(f"\nScanning for false-positive ambiguity nodes", flush=True)
    collapsed_tree = {}
    total_collapses = 0

    for rel_name in relations:
        print(f"\n  ── Relation: {rel_name} ──", flush=True)
        original_node = deepcopy(story_tree[rel_name])
        collapsed_node = walk_and_collapse(original_node, model, story_text, rel_name)
        collapsed_tree[rel_name] = collapsed_node

        def count_ambiguous(n):
            c = 1 if n.get("ambiguous") else 0
            for child in n.get("user", {}).values():
                c += count_ambiguous(child)
            return c

        orig_amb = count_ambiguous(story_tree[rel_name])
        new_amb = count_ambiguous(collapsed_node)
        collapses_here = orig_amb - new_amb
        if collapses_here > 0:
            total_collapses += collapses_here
            print(f"  → {collapses_here} node(s) collapsed in {rel_name}", flush=True)
        else:
            print(f"  → No false positives in {rel_name}", flush=True)

    print(f"\nSaving results ({total_collapses} total collapses)", flush=True)

    output_data = {story_id: collapsed_tree}
    save_json(output_data, output_tree_path)
    print(f"  Tree saved: {output_tree_path}", flush=True)

    viz_text = generate_full_visualization(story_id, output_data)
    output_viz_path.parent.mkdir(parents=True, exist_ok=True)
    output_viz_path.write_text(viz_text, encoding="utf-8")
    print(f"  Visualization saved: {output_viz_path}", flush=True)

    all_dataset_records = []
    for rel_name, rel_node in collapsed_tree.items():
        dialogues = tree_to_dialogues(story_id, rel_name, rel_node)
        for dialogue in dialogues:
            all_dataset_records.append({
                "story_id": story_id,
                "target_relation": rel_name,
                "dialogue": dialogue,
            })
    save_json(all_dataset_records, output_dataset_path)
    print(f"  Dataset saved: {output_dataset_path}", flush=True)

    return {
        "story_id": story_id,
        "relations": len(relations),
        "collapses": total_collapses,
        "tree": str(output_tree_path),
        "dataset": str(output_dataset_path),
        "visualization": str(output_viz_path),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global _LLM_CALL_COUNT
    _LLM_CALL_COUNT = 0

    parser = argparse.ArgumentParser(description="Collapse false-positive ambiguity nodes (Step 4)")
    parser.add_argument("--story-id", default=None, help="Single story ID (e.g., 5238)")
    parser.add_argument("--story-ids", default=None, help="Comma-separated story IDs (e.g., 5238,2006,2278)")
    parser.add_argument("--dotenv-path", default=None)
    parser.add_argument("--gemini-api-key", default=None)
    parser.add_argument("--groq-api-key", default=None, help="GROQ API key for fallback if Gemini fails")
    parser.add_argument("--groq-model", default=None, help="Optional GROQ fallback model override")
    parser.add_argument("--model", default=DEFAULT_GEMINI_PRO_MODEL)
    parser.add_argument("--coqa-path", type=Path, default=DEFAULT_COQA_PATH)
    args = parser.parse_args()

    story_ids = parse_story_ids(args.story_id, args.story_ids)
    if not story_ids:
        raise ValueError("Provide --story-id or --story-ids.")

    print(f"Starting collapse_false_positives", flush=True)
    print(f"Story IDs        : {story_ids}", flush=True)
    print(f"Model            : {args.model}", flush=True)

    print(f"[1/3] Resolving Gemini/GROQ configuration", flush=True)
    gemini_api_key: Optional[str] = None
    try:
        gemini_api_key = resolve_gemini_api_key(args.gemini_api_key, args.dotenv_path)
        print("Gemini API key configured", flush=True)
    except ValueError as exc:
        print(f"Gemini unavailable: {exc}", flush=True)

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
        print(f"GROQ fallback ready with {len(groq_api_keys)} key(s)", flush=True)
    except ValueError as exc:
        print(f"GROQ fallback disabled: {exc}", flush=True)

    model = build_gemini_groq_fallback_client(
        gemini_api_key=gemini_api_key,
        gemini_model_name=args.model,
        groq_api_keys=groq_api_keys,
        groq_models=groq_models,
        verbose=True,
    )

    print(f"\n[2/3] Processing stories", flush=True)
    overall_start = perf_counter()
    results: List[Dict[str, Any]] = []
    failed: List[str] = []
    total = len(story_ids)

    for index, story_id in enumerate(story_ids, start=1):
        print(f"\n[Progress] Starting story {index}/{total} (ID: {story_id})", flush=True)
        try:
            result = process_story(story_id=story_id, model=model, coqa_path=args.coqa_path)
            results.append(result)
            print(
                f"[Progress] Done {index}/{total} | Success: {len(results)} | Failed: {len(failed)}",
                flush=True,
            )
        except Exception as exc:
            failed.append(story_id)
            print(f"\n[ERROR] Story {story_id} failed: {exc}", flush=True)
            print(
                f"[Progress] Done {index}/{total} | Success: {len(results)} | Failed: {len(failed)}",
                flush=True,
            )

    elapsed = perf_counter() - overall_start

    print(f"\n[3/3] Summary", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"  Total stories requested : {len(story_ids)}", flush=True)
    print(f"  Successful             : {len(results)}", flush=True)
    print(f"  Failed                 : {len(failed)}", flush=True)
    if failed:
        print(f"  Failed IDs             : {failed}", flush=True)
    print(f"  Total collapses        : {sum(r['collapses'] for r in results)}", flush=True)
    print(f"  Time elapsed           : {elapsed:.1f}s ({elapsed/60:.1f} min)", flush=True)
    print(f"{'='*60}", flush=True)

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
