"""
Step 3: Post-processing to improve naturalness of generated dialogues — v2.

v2 changes: adds OpenRouter as a third LLM backend (Gemini → GROQ → OpenRouter).

Uses Gemini Pro (or fallback) to rewrite mechanical LLM-generated text into
natural, human-like conversations while preserving tree structure exactly.

Usage (as module):
  python -m ambiguity_clarification_pipeline.kg_pipeline.step3_postprocessing.postprocess_v2 --story-id 5238
"""

import argparse
import json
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
    CONVERSATIONAL_TREES_DIR,
    TREE_VISUALIZATIONS_DIR,
    POSTPROCESSED_TREES_DIR,
    POSTPROCESSED_DATASETS_DIR,
    POSTPROCESSED_VIZ_DIR,
)
from ...shared.env_utils_v2 import (
    resolve_gemini_api_key,
    resolve_groq_api_keys,
    resolve_groq_model_candidates,
    resolve_openrouter_api_keys,
    resolve_openrouter_model_candidates,
)
from ...shared.gemini_client import (
    build_gemini_groq_fallback_client,
    GeminiGroqFallbackClient,
    configure_gemini_model,
    gemini_llm_call,
    _TextResponse,
)
from ...shared.openrouter_client import OpenRouterLLMClient
from ...shared.json_utils import load_json, save_json, extract_json_from_response
from ...shared.tree_visualization import write_visualization


_LLM_CALL_COUNT = 0


def build_llm_client(
    gemini_api_key: Optional[str],
    gemini_model_name: str,
    groq_api_keys: Optional[List[str]],
    groq_models: Optional[List[str]],
    openrouter_api_keys: Optional[List[str]],
    openrouter_models: Optional[List[str]],
    verbose: bool = True,
) -> Any:
    """Build Gemini → GROQ → OpenRouter client."""
    has_gemini = bool((gemini_api_key or "").strip())
    has_groq = bool(groq_api_keys)

    gemini_model = None
    gemini_init_error: Optional[Exception] = None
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
            )
        )

    raise ValueError(
        "No LLM backend configured. Provide Gemini, GROQ, or OpenRouter credentials."
    )


class _OpenRouterShim:
    def __init__(self, client: OpenRouterLLMClient) -> None:
        self._client = client

    def generate_text(self, prompt: str, label: str = "", verbose: Optional[bool] = None) -> str:
        if label and (verbose is None or verbose):
            print(f"  [LLM] {label} [OpenRouter]", flush=True)
        return self._client.call(prompt)

    def generate_content(self, prompt: str) -> Any:
        return _TextResponse(self.generate_text(prompt, verbose=False))


def load_story_text(story_id: str, coqa_path: Path) -> str:
    data = load_json(coqa_path)
    entries = data["data"]
    target = str(story_id)
    for entry in entries:
        if isinstance(entry, dict) and str(entry.get("id")) == target:
            return entry.get("story", "")
    try:
        index = int(target)
    except ValueError as exc:
        raise KeyError(f"Story ID {story_id} not found by CoQA `id` and is not numeric") from exc
    if index < 0 or index >= len(entries):
        raise IndexError(f"Story ID {story_id} out of CoQA bounds (0-{len(entries)-1})")
    return entries[index]["story"]


def llm_call(model: Any, prompt: str, label: str = "") -> str:
    global _LLM_CALL_COUNT
    _LLM_CALL_COUNT += 1
    return gemini_llm_call(model, prompt, label=f"[{_LLM_CALL_COUNT}] {label}", verbose=True)


# ── Post-processing prompt ────────────────────────────────────────────────────

POSTPROCESS_PROMPT = """You are an expert conversational dataset editor. Your job is to take a machine-generated clarification dialogue tree and rewrite ALL the natural-language text to sound like a real, natural human conversation — while keeping the tree structure and entity data completely untouched.

## STORY CONTEXT

Read this story carefully. Every answer and clarification must be accurate with respect to THIS story:

{story}

## TARGET RELATION

"{relation_name}" — this is the semantic relation being disambiguated in this conversation tree.

## TREE OVERVIEW (read-only — for your comprehension)

Here is a visual overview of the conversation tree. Use this to understand the overall flow before editing:

```
{tree_visualization}
```

## TREE TO EDIT (JSON)

Below is the exact JSON tree you must edit. Rewrite ONLY the text fields listed in the rules below.

```json
{relation_tree_json}
```

## WHAT YOU MUST FIX

Fix ALL of the following problems. Each category is critical:

### Problem 1: Pronoun Overuse & Repetitive Patterns
The pipeline generates replies like "It is X", "I think it is X", "It has to be X" over and over. Real humans don't talk like this.

✗ BAD (current): "It is Maria Shriver"
✓ GOOD: "I was asking about Maria Shriver"

✗ BAD: "It has to be Eunice Kennedy Shriver"
✓ GOOD: "Eunice Kennedy Shriver, yes"

✗ BAD: "I think it is Maria Shriver" / "I would say Maria Shriver"
✓ GOOD: "Maria Shriver" / "The one about Maria Shriver" / "I meant Maria Shriver"

Vary the phrasing! Each user reply should feel different from the others.

### Problem 2: Mechanical / Robotic Answers
The pipeline generates template-style answers that sound machine-generated.

✗ BAD: "This is related to Eunice Kennedy Shriver"
✓ GOOD: "Maria Shriver is the daughter of Eunice Kennedy Shriver"

✗ BAD: "They attended Eunice Shriver's Wake"
✓ GOOD: "Maria Shriver attended her mother's public wake at Our Lady of Victory Church"

✗ BAD: "It is located in Massachusetts"
✓ GOOD: "Centerville is located in Massachusetts"

Final answers should be informative sentences that a knowledgeable person would say. Reference the story to make answers specific.

### Problem 3: Semantic Errors from Knowledge Graph
Sometimes the pipeline's clarification questions are semantically wrong for the relation being discussed.

✗ BAD (LOCATED_IN relation): "Are you asking about the family connections of Eunice Kennedy Shriver?"
✓ GOOD (LOCATED_IN relation): "Do you mean Eunice Kennedy Shriver or Maria Shriver?"

If a clarification question mentions concepts from a DIFFERENT relation, rewrite it to be about the correct relation — but still name the options BY NAME ONLY (see Problem 5).

### Problem 5: Clarification Questions Must Name Options BY NAME ONLY
The clarification question's ONLY job is to ask which option the user meant. It must list the option names and NOTHING else — no descriptor, no role, no relative clause, and it must NEVER reveal or hint at any option's answer. Do not let a natural-sounding rewrite smuggle the answer into the question.

✗ BAD: "Do you mean Silas Watson, who's Kenneth's guardian, or Kenneth Forbes, who's friends with the girls?"
✓ GOOD: "Do you mean Silas Watson or Kenneth Forbes?"

✗ BAD: "Do you mean Ormsgill speaking to Nares, or Nares speaking to Ormsgill?"
✓ GOOD: "Do you mean Ormsgill or Nares?"

✗ BAD: "Are you talking about the Dominican Republic Embassy that didn't answer phone calls, or the Venezuelan Embassy that never responded?"
✓ GOOD: "Do you mean the Dominican Republic Embassy or the Venezuelan Embassy?"

Use the SAME option names already present in the question (the `"user"` keys / `"clarification_options"`); just strip any descriptor or answer-leaking clause. Keep it one short, natural sentence.

### Problem 4: Contextual Irrelevance & Inaccuracy
- Verify EVERY final answer against the story text.
- Each branch's answer should be SPECIFIC to the entity the user chose.
- If two sibling branches have identical answers but the story says different things, differentiate them.
- Initial questions should sound naturally ambiguous.

## STRICT RULES — WHAT YOU MUST PRESERVE EXACTLY

1. **`"ambiguous"`** — every `true` / `false` stays exactly as-is
2. **`"clarification_options"`** — the exact same arrays, same order
3. **`"FinalAnswer"`** — the exact same arrays, same order
4. **`"user"` keys** — dictionary keys must remain exactly the same strings
5. **Tree shape** — do NOT add/remove nodes, branches, or nesting levels

## FIELDS YOU MUST REWRITE

- `"initial_question"`
- `"clarification_question"`
- `"user_reply"`
- `"final_answer_text"`

## OUTPUT FORMAT

Return ONLY the cleaned relation tree as a JSON object. Start directly with `{{"ambiguous": ...}}`.

```json
<your cleaned tree here>
```
"""


def generate_relation_viz(relation_name: str, node: Dict[str, Any]) -> str:
    """Generate a minimal text visualization for a single relation's tree."""
    lines: List[str] = []

    def _render(n: Dict, prefix: str, is_last: bool, is_root: bool) -> None:
        connector = "└── " if is_last else "├── "
        child_prefix = "    " if is_last else "│   "

        if is_root:
            iq = n.get("initial_question", "N/A")
            lines.append(f'{prefix}└── ❓ Initial Q: "{iq}"')
            cq = n.get("clarification_question", "")
            if cq:
                lines.append(f'{prefix}    └── 🔎 Clarification: "{cq}"')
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
            lines.append(f'{content_prefix}└── 🔎 Clarification: "{cq}"')
            if "user" in n:
                keys = list(n["user"].keys())
                for i, key in enumerate(keys):
                    _render(n["user"][key], content_prefix + "    ", i == len(keys) - 1, False)
        else:
            fa_text = n.get("final_answer_text", "N/A")
            lines.append(f'{content_prefix}└── ✅ FINAL: "{fa_text}"')

    lines.append(f"├── {relation_name}")
    _render(node, "    ", True, True)
    return "\n".join(lines)


def _count_tree_nodes(node: Dict[str, Any]) -> Dict[str, int]:
    counts = {"total": 1, "ambiguous": 0, "leaf": 0, "text_fields": 0}
    if node.get("ambiguous"):
        counts["ambiguous"] += 1
    if node.get("ambiguous") is False:
        counts["leaf"] += 1
    for field in ("initial_question", "clarification_question", "user_reply", "final_answer_text"):
        if field in node:
            counts["text_fields"] += 1
    for child in node.get("user", {}).values():
        child_counts = _count_tree_nodes(child)
        for k in counts:
            counts[k] += child_counts[k]
    return counts


def _collect_text_fields(node: Dict[str, Any], path: str = "root") -> List[tuple]:
    fields = []
    for field in ("initial_question", "clarification_question", "user_reply", "final_answer_text"):
        if field in node:
            fields.append((f"{path}.{field}", node[field]))
    for key, child in node.get("user", {}).items():
        fields.extend(_collect_text_fields(child, f"{path} → {key}"))
    return fields


def _assert_user_subtree_preserved(
    original: Dict[str, Any],
    cleaned: Dict[str, Any],
    relation_name: str,
) -> None:
    """Reject LLM responses that silently collapse a non-empty ``user`` subtree.

    Some models (notably truncated free-tier responses) return a top-level
    structure with ``"user": {}`` even when the original had populated branches.
    The downstream ``regenerate_dialogues`` would then emit zero dialogues,
    silently destroying the relation. Raise so the caller keeps the original.
    """
    def _walk(orig: Any, clean: Any, path: str) -> None:
        if not isinstance(orig, dict) or not isinstance(clean, dict):
            return
        orig_users = orig.get("user")
        clean_users = clean.get("user")
        if isinstance(orig_users, dict) and orig_users:
            if not isinstance(clean_users, dict) or not clean_users:
                raise ValueError(
                    f"LLM dropped 'user' subtree at {path}: "
                    f"original had {len(orig_users)} branch(es), cleaned is empty"
                )
            for key, orig_child in orig_users.items():
                clean_child = clean_users.get(key)
                if clean_child is None:
                    raise ValueError(
                        f"LLM dropped branch '{key}' under {path}"
                    )
                _walk(orig_child, clean_child, f"{path} → {key}")
        # Every text field present in the original must also be present and
        # non-empty in the cleaned node. Without this check, the LLM can
        # silently strip `user_reply` / `final_answer_text` from a leaf, and
        # downstream dataset/viz code falls back to "UNKNOWN" / "N/A".
        for field in ("initial_question", "clarification_question",
                      "user_reply", "final_answer_text"):
            if field in orig and orig.get(field):
                if not isinstance(clean.get(field), str) or not clean.get(field).strip():
                    raise ValueError(
                        f"LLM dropped text field '{field}' at {path}"
                    )

    _walk(original, cleaned, relation_name)


def postprocess_relation(
    model: Any,
    story_text: str,
    relation_name: str,
    relation_tree: Dict[str, Any],
    tree_viz_text: str = "",
) -> Dict[str, Any]:
    """Send one relation's tree + visualization to the LLM for cleanup."""
    tree_json_str = json.dumps(relation_tree, indent=2, ensure_ascii=False)

    if not tree_viz_text.strip():
        print("      Viz: generating inline (no external viz available)", flush=True)
        tree_viz_text = generate_relation_viz(relation_name, relation_tree)
    else:
        print(f"      Viz: using extracted section ({len(tree_viz_text)} chars)", flush=True)

    stats = _count_tree_nodes(relation_tree)
    print(
        f"      Tree stats: {stats['total']} nodes, {stats['ambiguous']} ambiguous, "
        f"{stats['leaf']} leaves, {stats['text_fields']} text fields",
        flush=True,
    )

    prompt = POSTPROCESS_PROMPT.format(
        story=story_text,
        relation_name=relation_name,
        relation_tree_json=tree_json_str,
        tree_visualization=tree_viz_text,
    )
    print(f"      Prompt size: {len(prompt)} chars (~{len(prompt)//4} tokens)", flush=True)
    print(f"      Sending to LLM...", flush=True)

    response_text = llm_call(model, prompt, label=f"Postprocess relation '{relation_name}'")

    print(f"      Parsing JSON from response...", flush=True)
    cleaned_tree = extract_json_from_response(response_text)

    _assert_user_subtree_preserved(relation_tree, cleaned_tree, relation_name)

    original_fields = _collect_text_fields(relation_tree)
    cleaned_fields = _collect_text_fields(cleaned_tree)

    print(f"\n      ──── Before → After comparison for '{relation_name}' ───", flush=True)
    for (path, orig_val), (_, clean_val) in zip(original_fields, cleaned_fields):
        changed = " ✏️  CHANGED" if orig_val != clean_val else " ✔ same"
        short_path = path.split(".")[-1]
        node_path = path.rsplit(".", 1)[0]
        print(f"      │ {node_path}", flush=True)
        print(f"      │   {short_path}:{changed}", flush=True)
        if orig_val != clean_val:
            print(f"      │     BEFORE: \"{orig_val[:100]}{'...' if len(orig_val) > 100 else ''}\"", flush=True)
            print(f"      │     AFTER : \"{clean_val[:100]}{'...' if len(clean_val) > 100 else ''}\"", flush=True)
    print(f"      ──── End comparison ───", flush=True)

    changes_count = sum(1 for (_, o), (_, c) in zip(original_fields, cleaned_fields) if o != c)
    print(f"      Summary: {changes_count}/{len(original_fields)} text fields modified", flush=True)

    validate_structure_preserved(relation_tree, cleaned_tree, relation_name)
    return cleaned_tree


def validate_structure_preserved(
    original: Dict[str, Any],
    cleaned: Dict[str, Any],
    context: str = "",
) -> None:
    errors: List[str] = []

    def check_node(orig: Dict, clean: Dict, path: str) -> None:
        if orig.get("ambiguous") != clean.get("ambiguous"):
            errors.append(
                f"{path}: 'ambiguous' changed from {orig.get('ambiguous')} to {clean.get('ambiguous')}"
            )
        if "clarification_options" in orig:
            if orig.get("clarification_options", []) != clean.get("clarification_options", []):
                errors.append(f"{path}: 'clarification_options' was modified")
        if "FinalAnswer" in orig:
            if orig.get("FinalAnswer", []) != clean.get("FinalAnswer", []):
                errors.append(f"{path}: 'FinalAnswer' was modified")
        if "user" in orig:
            orig_keys = set(orig["user"].keys())
            clean_keys = set(clean.get("user", {}).keys())
            if orig_keys != clean_keys:
                errors.append(f"{path}: 'user' keys changed from {orig_keys} to {clean_keys}")
            for key in orig_keys & clean_keys:
                check_node(orig["user"][key], clean["user"][key], f"{path} → {key}")

    check_node(original, cleaned, context or "root")

    if errors:
        print(f"\n      ⚠️  Structure validation WARNINGS for '{context}':", flush=True)
        for err in errors:
            print(f"          {err}", flush=True)
        print("          (Keeping cleaned version anyway — review manually)", flush=True)
    else:
        print(f"      ✔ Structure validation passed — all structural fields preserved", flush=True)


def tree_to_dialogues(
    story_id: str,
    relation_name: str,
    node: Dict[str, Any],
    dialogue_so_far: List[Dict[str, str]],
    prior_turns_so_far: int = 0,
) -> List[Dict[str, Any]]:
    """Walk a cleaned relation tree and emit one dialogue per ambiguous leaf path.

    Reads the branch-independent ``prior_turns`` block attached to the relation
    root (mirrored onto the cleaned tree by ``_reattach_prior_turns``) and
    prepends it once, so the postprocessed dataset retains the K-extension prior
    context that Step 2 generated.
    """
    results: List[Dict[str, Any]] = []

    # Prior turns are a shared block on the relation root (only present at the
    # top of the walk). Splice them in front of the dialogue once.
    prior_turns = node.get("prior_turns") or []
    if isinstance(prior_turns, list) and prior_turns:
        dialogue_so_far = list(prior_turns) + list(dialogue_so_far)
        prior_turns_so_far = len(prior_turns) // 2

    if node.get("ambiguous") is False:
        final_text = node.get("final_answer_text", "N/A")
        full_dialogue = dialogue_so_far + [{"speaker": "assistant", "text": final_text}]
        results.append({
            "story_id": story_id,
            "target_relation": relation_name,
            "dialogue": full_dialogue,
            "prior_turns_count": prior_turns_so_far,
        })
        return results

    clarification = node.get("clarification_question", "")
    dialogue_with_clarification = dialogue_so_far + [
        {"speaker": "assistant", "text": clarification}
    ]

    for option_key, child_node in node.get("user", {}).items():
        user_reply = child_node.get("user_reply", option_key)
        # Prior turns (if any) were already spliced into dialogue_with_clarification
        # at the top of this call via dialogue_so_far — just carry the count down.
        branch_dialogue = (
            list(dialogue_with_clarification)
            + [{"speaker": "user", "text": user_reply}]
        )
        results.extend(
            tree_to_dialogues(
                story_id,
                relation_name,
                child_node,
                branch_dialogue,
                prior_turns_so_far=prior_turns_so_far,
            )
        )

    return results


def regenerate_dialogues(
    story_id: str,
    cleaned_tree: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    all_dialogues: List[Dict[str, Any]] = []
    story_data = cleaned_tree.get(story_id, {})
    for relation_name, relation_node in story_data.items():
        initial_question = relation_node.get("initial_question", "")
        base_dialogue = [{"speaker": "user", "text": initial_question}]
        dialogues = tree_to_dialogues(story_id, relation_name, relation_node, base_dialogue)
        all_dialogues.extend(dialogues)
        print(f"  Relation '{relation_name}': {len(dialogues)} dialogue branches", flush=True)
        for d_idx, d in enumerate(dialogues, 1):
            turns = len(d['dialogue'])
            print(f"    Branch {d_idx}: {turns} turns", flush=True)
    return all_dialogues


def _extract_relation_viz(full_viz_text: str, relation_name: str) -> str:
    """Extract the section of the full tree visualization relevant to one relation."""
    if not full_viz_text.strip():
        return ""

    lines = full_viz_text.splitlines()
    start_idx = None
    end_idx = None

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.endswith(relation_name) and ("├── " in line or "└── " in line):
            if stripped == f"├── {relation_name}" or stripped == f"└── {relation_name}":
                start_idx = i
                break

    if start_idx is None:
        return ""

    header_indent = len(lines[start_idx]) - len(lines[start_idx].lstrip())
    for i in range(start_idx + 1, len(lines)):
        line = lines[i]
        if not line.strip():
            continue
        current_indent = len(line) - len(line.lstrip())
        stripped = line.strip()
        if current_indent <= header_indent and ("├── " in stripped or "└── " in stripped):
            if not stripped.startswith("│") and not stripped.startswith("🗣") and not stripped.startswith("✅"):
                end_idx = i
                break

    if end_idx is None:
        end_idx = len(lines)

    return "\n".join(lines[start_idx:end_idx]).rstrip()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    global _LLM_CALL_COUNT
    _LLM_CALL_COUNT = 0

    parser = argparse.ArgumentParser(
        description="Post-process conversational datasets (v2 — adds OpenRouter backend)."
    )
    parser.add_argument("--story-id", required=True)
    parser.add_argument("--model", default=DEFAULT_GEMINI_PRO_MODEL)
    parser.add_argument("--gemini-api-key", default=None)
    parser.add_argument("--groq-api-key", default=None)
    parser.add_argument("--groq-model", default=None)
    parser.add_argument("--openrouter-api-key", default=None, help="OpenRouter API key")
    parser.add_argument("--openrouter-model", default=None, help="OpenRouter model override")
    parser.add_argument("--dotenv-path", default=None)
    parser.add_argument("--coqa-path", type=Path, default=DEFAULT_COQA_PATH)
    parser.add_argument("--input-tree", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")

    args = parser.parse_args()
    story_id = str(args.story_id)

    start_time = perf_counter()
    print("=" * 60)
    print("  POST-PROCESSING CONVERSATIONAL DATASET (v2)")
    print(f"  Story ID : {story_id}")
    print(f"  Model    : {args.model}")
    print("=" * 60)

    print("\n[1/7] Resolving LLM configuration", flush=True)

    gemini_api_key: Optional[str] = None
    try:
        gemini_api_key = resolve_gemini_api_key(args.gemini_api_key, args.dotenv_path)
        print("  Gemini API key configured", flush=True)
    except ValueError as exc:
        print(f"  Gemini unavailable: {exc}", flush=True)

    groq_api_keys: List[str] = []
    groq_models: List[str] = []
    try:
        groq_api_keys = resolve_groq_api_keys(args.groq_api_key, args.dotenv_path)
        groq_models = resolve_groq_model_candidates(args.groq_model, args.dotenv_path)
        print(f"  GROQ fallback ready with {len(groq_api_keys)} key(s)", flush=True)
    except ValueError as exc:
        print(f"  GROQ fallback disabled: {exc}", flush=True)

    openrouter_api_keys: List[str] = []
    openrouter_models: List[str] = []
    try:
        openrouter_api_keys = resolve_openrouter_api_keys(args.openrouter_api_key, args.dotenv_path)
        openrouter_models = resolve_openrouter_model_candidates(args.openrouter_model, args.dotenv_path)
        print(f"  OpenRouter fallback ready with {len(openrouter_api_keys)} key(s) → {openrouter_models}", flush=True)
    except ValueError as exc:
        print(f"  OpenRouter fallback disabled: {exc}", flush=True)

    model = build_llm_client(
        gemini_api_key=gemini_api_key,
        gemini_model_name=args.model,
        groq_api_keys=groq_api_keys,
        groq_models=groq_models,
        openrouter_api_keys=openrouter_api_keys,
        openrouter_models=openrouter_models,
        verbose=not args.quiet,
    )

    print("\n[2/7] Loading story text from CoQA", flush=True)
    story_text = load_story_text(story_id, args.coqa_path)
    print(f"  Story length: {len(story_text)} chars", flush=True)

    print("\n[3/7] Loading conversational ambiguity tree", flush=True)
    if args.input_tree:
        tree_path = args.input_tree
    else:
        tree_path = CONVERSATIONAL_TREES_DIR / f"conversational_dataset_ambiguity_tree_{story_id}.json"

    if not tree_path.exists():
        print(f"  [ERROR] Tree file not found: {tree_path}", file=sys.stderr)
        sys.exit(1)

    full_tree = load_json(tree_path)
    story_data = full_tree.get(story_id, {})
    relation_names = list(story_data.keys())
    print(f"  Loaded tree with {len(relation_names)} relations: {relation_names}", flush=True)

    if not relation_names:
        print("  No relations to process. Exiting.", flush=True)
        sys.exit(0)

    print("\n[4/7] Loading tree visualization for LLM context", flush=True)
    viz_path = TREE_VISUALIZATIONS_DIR / f"conversational_dataset_tree_visualization_{story_id}.txt"
    full_viz_text = ""
    if viz_path.exists():
        full_viz_text = viz_path.read_text(encoding="utf-8", errors="replace")
        print(f"  Loaded visualization ({len(full_viz_text)} chars): {viz_path.name}", flush=True)
    else:
        print("  Visualization file not found — will generate inline from tree JSON", flush=True)

    print(f"\n[5/7] Post-processing {len(relation_names)} relations", flush=True)
    cleaned_tree: Dict[str, Any] = {story_id: {}}

    for idx, relation_name in enumerate(relation_names, start=1):
        print(f"\n  [{idx}/{len(relation_names)}] Relation: {relation_name}", flush=True)
        original_node = story_data[relation_name]

        relation_viz = _extract_relation_viz(full_viz_text, relation_name)
        if not relation_viz:
            relation_viz = generate_relation_viz(relation_name, original_node)

        try:
            cleaned_node = postprocess_relation(
                model=model,
                story_text=story_text,
                relation_name=relation_name,
                relation_tree=original_node,
                tree_viz_text=relation_viz,
            )
            cleaned_tree[story_id][relation_name] = cleaned_node
            print(f"  [{idx}/{len(relation_names)}] ✔ Cleaned successfully", flush=True)
        except Exception as e:
            print(f"  [{idx}/{len(relation_names)}] ✗ Error: {e}", flush=True)
            print(f"  Keeping original for relation '{relation_name}'", flush=True)
            cleaned_tree[story_id][relation_name] = deepcopy(original_node)

    print("\n[6/7] Regenerating flat dialogues from cleaned tree", flush=True)
    cleaned_dialogues = regenerate_dialogues(story_id, cleaned_tree)
    print(f"  Generated {len(cleaned_dialogues)} dialogue branches", flush=True)

    print("\n[7/7] Saving outputs", flush=True)
    tree_out = POSTPROCESSED_TREES_DIR / f"postprocessed_ambiguity_tree_{story_id}.json"
    dataset_out = POSTPROCESSED_DATASETS_DIR / f"postprocessed_dataset_{story_id}.json"
    viz_out = POSTPROCESSED_VIZ_DIR / f"postprocessed_tree_visualization_{story_id}.txt"

    save_json(cleaned_tree, tree_out)
    save_json(cleaned_dialogues, dataset_out)
    write_visualization(cleaned_tree, viz_out)

    elapsed = perf_counter() - start_time
    print("\n" + "=" * 60)
    print("  POST-PROCESSING COMPLETE (v2)")
    print(f"  Story             : {story_id}")
    print(f"  Relations cleaned : {len(relation_names)}")
    print(f"  Dialogues         : {len(cleaned_dialogues)}")
    print(f"  Time elapsed      : {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"\n  Cleaned tree      : {tree_out}")
    print(f"  Cleaned dialogues : {dataset_out}")
    print(f"  Tree visualization: {viz_out}")
    print("=" * 60)


if __name__ == "__main__":
    main()
