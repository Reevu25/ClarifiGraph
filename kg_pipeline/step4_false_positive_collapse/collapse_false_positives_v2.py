"""
Step 4: False-positive ambiguity detection and collapse — v2.

v2 changes: adds OpenRouter as a third LLM backend (Gemini → GROQ → OpenRouter).

Usage (as module):
  python -m ambiguity_clarification_pipeline.kg_pipeline.step4_false_positive_collapse.collapse_false_positives_v2 --story-id 5238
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
from ...shared.env_utils_v2 import (
    resolve_gemini_api_key,
    resolve_groq_api_keys,
    resolve_groq_model_candidates,
    resolve_openrouter_api_keys,
    resolve_openrouter_model_candidates,
)
from ...shared.gemini_client import (
    GeminiGroqFallbackClient,
    configure_gemini_model,
    gemini_llm_call,
    _TextResponse,
)
from ...shared.openrouter_client import OpenRouterLLMClient
from ...shared.json_utils import load_json, save_json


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


def _parse_json_block(response_text: str) -> Optional[dict]:
    """Extract a JSON object from an LLM response (fenced ```json block first,
    then the first ``{...}`` span). Returns ``None`` if nothing parses."""
    try:
        fenced = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.IGNORECASE | re.DOTALL)
        blocks = fenced.findall(response_text or "")
        if blocks:
            return json.loads(blocks[0])
        start = (response_text or "").find("{")
        end = (response_text or "").rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(response_text[start:end + 1])
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    return None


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

A FALSE POSITIVE is ONLY when the options refer to the EXACT SAME entity/fact/event at different levels of SPATIAL or PHYSICAL granularity:
- A TOWN vs a BUILDING located in that town
- A COUNTRY vs a CITY in that country
- A GENERAL LOCATION vs a SPECIFIC ADDRESS within it
- AN EVENT which is PART OF A LARGER EVENT
- The key test: one option PHYSICALLY CONTAINS the other

EVERYTHING ELSE IS TRUE AMBIGUITY:
- Two DIFFERENT PEOPLE, even family members
- Two DIFFERENT EVENTS, even if related
- Two different ROLES or FACTS about related entities
- Options where the ANSWERS are meaningfully different

IMPORTANT: When in doubt, ALWAYS choose TRUE_AMBIGUITY.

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
    raw_options = node.get("clarification_options", [])
    options = raw_options if isinstance(raw_options, list) else []
    raw_user = node.get("user", {})
    user_branches = raw_user if isinstance(raw_user, dict) else {}

    options_text = ""
    for i, opt in enumerate(options):
        if isinstance(opt, list) and len(opt) > 0:
            entity = str(opt[0])
        elif isinstance(opt, str):
            entity = opt
        else:
            entity = str(opt)
        options_text += f"  {i+1}. {entity}\n"
    if not options_text:
        options_text = "  (no options listed)\n"

    answers_text = ""
    for key, branch in user_branches.items():
        if not isinstance(branch, dict):
            answers_text += f"  Option '{key}': (malformed branch)\n"
            continue
        fa_text = branch.get("final_answer_text", "")
        answers_text += f"  Option '{key}': {fa_text}\n"
    if not answers_text:
        answers_text = "  (no resolved answers available)\n"

    prompt = FALSE_POSITIVE_PROMPT.format(
        story=story_text,
        clarification_question=cq,
        options_text=options_text,
        answers_text=answers_text,
    )

    response_text = llm_call(
        model,
        prompt,
        label=f"Check false-positive for '{relation_name}' — '{cq[:60]}...'",
    )

    result = _parse_json_block(response_text)
    if isinstance(result, dict):
        return result
    print(f"      ⚠ Could not parse LLM response, treating as TRUE_AMBIGUITY", flush=True)
    return {"verdict": "TRUE_AMBIGUITY", "reason": "Parse failure", "merged_answer": ""}


# ── Per-option spurious-option pruning ───────────────────────────────────────
#
# The false-positive check above only *merges* a whole node when its options are
# the same thing at different spatial granularity. It cannot remove a single
# spurious option while keeping a genuine ambiguity among the rest — yet that is
# the common failure mode: a clarification option whose answer is actually about
# a different entity (mislabel), duplicates another option, or names an entity
# the story never has performing the asked relation (a navigation waypoint pulled
# in by the graph walk). This pass audits each option individually and drops the
# spurious ones, then rewrites the clarification question to name only survivors.

SPURIOUS_OPTION_PROMPT = """You are auditing the options offered for an ambiguous question, to REMOVE options that are not genuine, story-grounded answers.

## STORY
{story}

## THE ORIGINAL (AMBIGUOUS) QUESTION
"{initial_question}"

## CLARIFICATION THE SYSTEM ASKED
"{clarification_question}"

## OPTIONS — each with the answer that would be given if the user picked it
{options_block}

## YOUR TASK
For EACH option, decide whether the NAMED ENTITY is a genuine, distinct answer to the question, grounded in the story.

DROP an option (keep=false) ONLY when it is clearly spurious — any of:
1. MISLABELLED — the answer is actually about a DIFFERENT entity than the option names (the named entity did not perform the action/relation being asked about).
2. DUPLICATE — its answer means the same thing as another kept option's answer (same entity, same fact). Keep just one; drop the rest.
3. NOT GROUNDED — the story does not support the named entity being an answer to THIS question; it was dragged in incidentally and does not itself satisfy the relation.
4. REFLEXIVE / DEGENERATE — the option only "answers" the question by re-reading its referent as an entity already named in the question itself, producing a trivial restatement rather than a real competing reading. Example: for "Where did that happen?" an option "where <Place> is" whose answer is just "<Place> is in <Country>" — that treats the place named in the answer as the thing being located, instead of the event the question is about. Such an option is not a genuine alternative reading and should be dropped.

KEEP an option (keep=true) when the named entity genuinely and distinctly satisfies the question in the story — even a different person, a related-but-distinct event, or an answer reached through several steps. Multi-step but genuine answers are valid and must be kept.

RULES:
- WHEN IN DOUBT, KEEP. Do not drop a genuine distinct answer just because it is surprising.
- Never drop so many that fewer than 2 genuine options remain, UNLESS the options truly all collapse to one single answer.
- If you drop any option, rewrite the clarification question so it names ONLY the kept options. If you drop none, return the question unchanged.
- The rewritten clarification question MUST name the kept options BY NAME ONLY — bare entity names, nothing else. Do NOT append any descriptor, role, relative clause, or any part of an option's answer (no "X, who is …", no "X that did …"). It must NOT reveal or hint at any option's answer. Phrase it like "Do you mean X or Y?".

Return ONLY this JSON:
```json
{{
    "options": [
        {{"option": "<entity exactly as written above>", "keep": true, "reason": "one short sentence"}}
    ],
    "rewritten_clarification_question": "..."
}}
```
"""


def _option_keys(options: Any) -> List[str]:
    """Entity label of each option, tolerating ``[entity, rel]`` or bare strings."""
    keys: List[str] = []
    for opt in options if isinstance(options, list) else []:
        if isinstance(opt, list) and opt:
            keys.append(str(opt[0]))
        elif isinstance(opt, str):
            keys.append(opt)
        else:
            keys.append(str(opt))
    return keys


def _options_with_answers_block(node: Dict[str, Any]) -> str:
    """One line per option pairing the entity with its branch's resolved answer,
    so the judge sees each option and its answer together (not in two lists)."""
    options = node.get("clarification_options", [])
    user_branches = node.get("user", {}) if isinstance(node.get("user"), dict) else {}
    lines: List[str] = []
    for i, key in enumerate(_option_keys(options)):
        branch = user_branches.get(key, {})
        answer = branch.get("final_answer_text", "") if isinstance(branch, dict) else ""
        lines.append(f'  {i+1}. Option "{key}" -> answer: {answer or "(no answer)"}')
    return "\n".join(lines) if lines else "  (no options)"


def _match_option_key(name: str, keys: List[str]) -> Optional[str]:
    """Match an LLM-returned option name back to an actual option key (exact,
    then case-insensitive). Returns ``None`` if no key matches."""
    for k in keys:
        if k == name:
            return k
    low = name.strip().lower()
    for k in keys:
        if k.strip().lower() == low:
            return k
    return None


def prune_spurious_options(
    model: Any,
    story_text: str,
    node: Dict[str, Any],
    relation_name: str,
) -> tuple:
    """Audit a resolved ambiguous node's options and identify spurious ones.

    Returns ``(kept_keys, rewritten_clarification_question)`` when at least one
    option should be dropped, or ``(None, None)`` to keep everything as-is (also
    the safe response on any parse/validation failure). ``kept_keys`` preserves
    the original option order; ``rewritten_clarification_question`` may be
    ``None`` if the LLM did not supply one.
    """
    options = node.get("clarification_options")
    user_branches = node.get("user")
    if not isinstance(options, list) or not isinstance(user_branches, dict) or len(options) < 2:
        return None, None

    prompt = SPURIOUS_OPTION_PROMPT.format(
        story=story_text,
        initial_question=node.get("initial_question", "") or "",
        clarification_question=node.get("clarification_question", "") or "",
        options_block=_options_with_answers_block(node),
    )
    response_text = llm_call(
        model,
        prompt,
        label=f"Prune spurious options for '{relation_name}'",
    )
    result = _parse_json_block(response_text)
    if not isinstance(result, dict):
        print(f"      ⚠ Could not parse prune response — keeping all options", flush=True)
        return None, None

    decisions = result.get("options")
    if not isinstance(decisions, list) or not decisions:
        return None, None

    option_keys = _option_keys(options)
    drop: set = set()
    for d in decisions:
        if not isinstance(d, dict) or d.get("keep") is not False:
            continue
        match = _match_option_key(str(d.get("option", "")), option_keys)
        if match is not None:
            drop.add(match)

    if not drop:
        return None, None

    kept = [k for k in option_keys if k not in drop]
    # Guard against a pathological "drop everything" verdict.
    if len(kept) == 0:
        print(f"      ⚠ Prune would drop every option — ignoring, keeping all", flush=True)
        return None, None

    rewritten = result.get("rewritten_clarification_question")
    rewritten = rewritten.strip() if isinstance(rewritten, str) and rewritten.strip() else None
    return kept, rewritten


# ── Same-fact answer-equivalence collapse ────────────────────────────────────
#
# `prune_spurious_options` is deliberately conservative and keeps every genuine,
# distinct answer — including two *different people* who each satisfy the relation.
# But sometimes the branches resolve to answers that convey the SAME underlying
# fact or event, just phrased from different grammatical subjects:
#   • LACK     — "Amerli has no electricity"      vs "the residents are without electricity"
#   • ATTACKED — "Tom was attacked by Lew Flapp"   vs "Lew Flapp was attacked by Tom"  (one mutual fight)
#   • DEFENDED — "he defended his conservative record" vs "the adviser defended that record"
#   • PROHIBITS— "no texting during meals" (Linda) vs "no texting during meals" (Gary)
# In each case the asker learns the same thing whichever option they pick, so the
# "ambiguity" is spurious. This pass groups options whose answers mean the same
# fact/event, keeps one representative per group, and — if everything collapses to
# a single group — turns the node into one plain answer (the relation is then
# dropped as not genuinely ambiguous). It is strictly about ANSWER equivalence,
# not subject identity: genuinely distinct answers (Janis Joplin vs Jimi Hendrix,
# both "career shortened by addiction" but about different people and different
# facts) are KEPT.

EQUIVALENT_ANSWER_PROMPT = """You are auditing the options offered for an ambiguous question to find options that, despite different wording, lead to ANSWERS THAT MEAN THE SAME THING — so the user would learn the same fact whichever they picked.

## STORY
{story}

## THE ORIGINAL (AMBIGUOUS) QUESTION
"{initial_question}"

## CLARIFICATION THE SYSTEM ASKED
"{clarification_question}"

## OPTIONS — each with the answer that would be given if the user picked it
{options_block}

## YOUR TASK
Partition the options into GROUPS. Put two options in the SAME group ONLY when their answers convey the SAME underlying fact or event — i.e. a reader who asked the original question would gain no new information by distinguishing them. This includes:
1. SAME ENTITY at different granularity or named differently (a town vs "its residents"; a person vs "he").
2. ONE EVENT OR RELATION described from two sides — the SAME pair of entities in a single relation, only with the roles/direction swapped (X attacked Y vs Y was attacked by X; "Ormsgill spoke to Nares" vs "Nares spoke to Ormsgill"; X married Y vs Y married X). This is the same single fact viewed from either end, NOT two competing answers — the only thing that differs is which participant is named first. Whenever two options' answers describe the same relation over the SAME set of participants with the direction merely flipped, GROUP THEM. The opening question ("Who was he talking to?") cannot encode that direction, so the two are not genuinely distinct referents.
3. SAME FACT restated (both answers assert the same core fact, even if one adds a minor detail).

Keep options in SEPARATE groups when their answers are genuinely different facts — most importantly, when they are about DIFFERENT PEOPLE OR THINGS that each independently satisfy the question (e.g. Janis Joplin vs Jimi Hendrix both having careers shortened by addiction: two different people, two different facts — DO NOT group).

RULES:
- BE CONSERVATIVE. When unsure whether two answers are the same fact, put them in SEPARATE groups.
- For each group, pick the representative whose answer is the MOST COMPLETE (longest, most informative).
- If every option ends up in its own group (nothing is equivalent), return each as a singleton group.
- If you merge any options, rewrite the clarification question so it names ONLY the representatives. If nothing merges, return the question unchanged.
- The rewritten clarification question MUST name the representatives BY NAME ONLY — bare entity names, nothing else. Do NOT append any descriptor, role, relative clause, or any part of an option's answer. It must NOT reveal or hint at any option's answer. Phrase it like "Do you mean X or Y?".

Return ONLY this JSON:
```json
{{
    "groups": [
        {{"options": ["<entity exactly as written above>", "..."], "representative": "<one of those entities>", "reason": "one short sentence"}}
    ],
    "rewritten_clarification_question": "..."
}}
```
"""


def collapse_equivalent_answers(
    model: Any,
    story_text: str,
    node: Dict[str, Any],
    relation_name: str,
) -> tuple:
    """Group a resolved ambiguous node's options by ANSWER equivalence (same
    underlying fact/event) and keep one representative per group.

    Returns ``(kept_keys, rewritten_clarification_question)`` when at least two
    options collapse into one group, or ``(None, None)`` to keep everything as-is
    (also the safe response on any parse/validation failure). ``kept_keys``
    preserves the original option order.
    """
    options = node.get("clarification_options")
    user_branches = node.get("user")
    if not isinstance(options, list) or not isinstance(user_branches, dict) or len(options) < 2:
        return None, None

    prompt = EQUIVALENT_ANSWER_PROMPT.format(
        story=story_text,
        initial_question=node.get("initial_question", "") or "",
        clarification_question=node.get("clarification_question", "") or "",
        options_block=_options_with_answers_block(node),
    )
    response_text = llm_call(
        model,
        prompt,
        label=f"Collapse equivalent answers for '{relation_name}'",
    )
    result = _parse_json_block(response_text)
    if not isinstance(result, dict):
        print(f"      ⚠ Could not parse equivalence response — keeping all options", flush=True)
        return None, None

    groups = result.get("groups")
    if not isinstance(groups, list) or not groups:
        return None, None

    option_keys = _option_keys(options)
    kept: List[str] = []
    seen_members: set = set()
    merged_any = False
    for group in groups:
        if not isinstance(group, dict):
            continue
        members_raw = group.get("options")
        members = [
            m for m in (
                _match_option_key(str(o), option_keys)
                for o in (members_raw if isinstance(members_raw, list) else [])
            ) if m is not None
        ]
        if not members:
            continue
        rep = _match_option_key(str(group.get("representative", "")), option_keys)
        if rep is None or rep not in members:
            rep = members[0]
        if len(members) > 1:
            merged_any = True
        for m in members:
            seen_members.add(m)
        if rep not in kept:
            kept.append(rep)

    # If the LLM omitted some options from every group, keep them (conservative).
    for k in option_keys:
        if k not in seen_members and k not in kept:
            kept.append(k)

    if not merged_any or len(kept) >= len(option_keys):
        return None, None
    if not kept:
        return None, None

    # Preserve original option order.
    kept_ordered = [k for k in option_keys if k in kept]
    rewritten = result.get("rewritten_clarification_question")
    rewritten = rewritten.strip() if isinstance(rewritten, str) and rewritten.strip() else None
    return kept_ordered, rewritten


def _apply_kept_keys(
    node: Dict[str, Any],
    user_branches: Dict[str, Any],
    options: List[Any],
    kept_keys: List[str],
    rewritten_cq: Optional[str],
    label: str,
) -> tuple:
    """Apply a ``(kept_keys, rewritten_cq)`` decision from a pruning/equivalence
    pass to ``node``.

    Returns ``(collapsed, node, user_branches, options)``. When ``collapsed`` is
    not ``None`` the node fully collapsed to a single answer and the caller should
    return it immediately. Otherwise ``node``/``user_branches``/``options`` are the
    updated (dropped-option) structures to keep processing.
    """
    dropped = [k for k in user_branches.keys() if k not in kept_keys]
    print(f"      ✂ {label}: dropped {len(dropped)} option(s): {dropped}", flush=True)

    if len(kept_keys) == 1:
        print(
            f"      ↓ One genuine option remains ('{kept_keys[0]}') — collapsing to a single answer",
            flush=True,
        )
        return _collapse_to_single_answer(node, user_branches.get(kept_keys[0], {})), node, user_branches, options

    new_user = {k: user_branches[k] for k in kept_keys if k in user_branches}
    new_options = [
        opt for opt in options
        if (opt[0] if isinstance(opt, list) and opt else opt) in kept_keys
    ]
    node = {**node, "user": new_user, "clarification_options": new_options}
    if rewritten_cq:
        node["clarification_question"] = rewritten_cq
    return None, node, new_user, new_options


def _collapse_to_single_answer(node: Dict[str, Any], survivor: Dict[str, Any]) -> Dict[str, Any]:
    """Turn an ambiguous node into a plain answer carrying the single surviving
    branch's answer (used when pruning leaves exactly one genuine option). Drops
    the clarification scaffolding; preserves non-structural keys (initial_question,
    user_reply, prior_turns, ...) so the rest of the pipeline keeps its metadata."""
    collapsed: Dict[str, Any] = {}
    for key, value in node.items():
        if key in _STRUCTURAL_KEYS_DROPPED_ON_COLLAPSE:
            continue
        collapsed[key] = value
    collapsed["ambiguous"] = False
    if isinstance(survivor, dict):
        collapsed["final_answer_text"] = survivor.get("final_answer_text", "") or ""
        collapsed["FinalAnswer"] = _collect_all_final_answers(survivor)
    else:
        collapsed["final_answer_text"] = ""
        collapsed["FinalAnswer"] = []
    return collapsed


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


_STRUCTURAL_KEYS_DROPPED_ON_COLLAPSE = {
    "ambiguous",
    "clarification_question",
    "clarification_options",
    "user",
    "final_answer_text",
    "FinalAnswer",
}


def collapse_node(node: Dict[str, Any], merged_answer: str) -> Dict[str, Any]:
    collapsed: Dict[str, Any] = {}
    # Preserve any non-structural keys (e.g. metadata added upstream) so we don't
    # silently drop fields the rest of the pipeline may rely on.
    for key, value in node.items():
        if key in _STRUCTURAL_KEYS_DROPPED_ON_COLLAPSE:
            continue
        collapsed[key] = value
    collapsed["ambiguous"] = False
    collapsed["final_answer_text"] = merged_answer
    collapsed["FinalAnswer"] = _collect_all_final_answers(node)
    return collapsed


def walk_and_collapse(
    node: Dict[str, Any],
    model: Any,
    story_text: str,
    relation_name: str,
    path: str = "root",
) -> Dict[str, Any]:
    if not node.get("ambiguous"):
        return node

    user_branches = node.get("user", {})
    if not isinstance(user_branches, dict):
        user_branches = {}

    if user_branches:
        new_user = {}
        for key, child in user_branches.items():
            if isinstance(child, dict):
                new_user[key] = walk_and_collapse(child, model, story_text, relation_name, f"{path} → {key}")
            else:
                new_user[key] = child
        node = {**node, "user": new_user}
        user_branches = new_user

    # An ambiguous node with no usable children can't be reasoned about — leave it alone.
    if not user_branches:
        print(f"\n    Skipping node at '{path}': ambiguous but has no children", flush=True)
        return node

    all_children_resolved = all(
        isinstance(child, dict) and not child.get("ambiguous", False)
        for child in user_branches.values()
    )

    if not all_children_resolved:
        return node

    options = node.get("clarification_options", [])
    if not isinstance(options, list) or len(options) < 2:
        # A "clarification" with fewer than 2 options is structurally degenerate.
        # Don't bother the LLM — just keep the node as-is.
        print(f"\n    Skipping node at '{path}': fewer than 2 clarification options", flush=True)
        return node

    print(f"\n    Checking node at '{path}':", flush=True)
    print(f"      Clarification: \"{node.get('clarification_question', '')[:80]}\"", flush=True)
    print(f"      Options: {[opt[0] if isinstance(opt, list) else opt for opt in options]}", flush=True)

    # Per-option prune: drop individual spurious options (mislabelled, duplicate,
    # or not grounded in the story) before judging the node as a whole. This is
    # what lets us remove e.g. a navigation-waypoint option while keeping the rest
    # of a genuine ambiguity intact.
    kept_keys, rewritten_cq = prune_spurious_options(model, story_text, node, relation_name)
    if kept_keys is not None:
        collapsed, node, user_branches, options = _apply_kept_keys(
            node, user_branches, options, kept_keys, rewritten_cq, "Pruned spurious"
        )
        if collapsed is not None:
            # Only one genuine answer survives — there is nothing left to clarify.
            return collapsed

    # Same-fact equivalence collapse: group options whose answers convey the SAME
    # underlying fact/event (a town vs its residents, one mutual event from both
    # sides, the same fact restated) and keep one representative each. Genuinely
    # distinct answers (different people/facts) are kept. If everything collapses
    # to a single group the node becomes one plain answer and the relation is
    # dropped downstream as not genuinely ambiguous.
    if isinstance(options, list) and len(options) >= 2:
        kept_keys, rewritten_cq = collapse_equivalent_answers(model, story_text, node, relation_name)
        if kept_keys is not None:
            collapsed, node, user_branches, options = _apply_kept_keys(
                node, user_branches, options, kept_keys, rewritten_cq, "Collapsed equivalent answers"
            )
            if collapsed is not None:
                return collapsed

    result = check_false_positive(model, story_text, node, relation_name)
    verdict = result.get("verdict", "TRUE_AMBIGUITY")
    reason = result.get("reason", "")
    merged_answer = result.get("merged_answer", "")
    if not isinstance(merged_answer, str):
        merged_answer = ""
    merged_answer = merged_answer.strip()

    # Sanity bounds on the merged answer — guard against the LLM returning an essay
    # or a stub that wouldn't make sense as a final_answer_text leaf.
    MAX_MERGED_ANSWER_CHARS = 1000
    MIN_MERGED_ANSWER_CHARS = 3
    merged_answer_ok = MIN_MERGED_ANSWER_CHARS <= len(merged_answer) <= MAX_MERGED_ANSWER_CHARS

    if verdict == "FALSE_POSITIVE" and merged_answer_ok:
        print(f"      ♻️  FALSE POSITIVE detected!", flush=True)
        print(f"      Reason: {reason}", flush=True)
        print(f"      Merged answer: \"{merged_answer[:100]}{'...' if len(merged_answer) > 100 else ''}\"", flush=True)
        return collapse_node(node, merged_answer)
    elif verdict == "FALSE_POSITIVE":
        # The LLM said FP but gave us nothing usable to merge with. Don't collapse blindly.
        print(f"      ⚠ FALSE_POSITIVE verdict but merged_answer is empty/invalid "
              f"(len={len(merged_answer)}) — keeping as TRUE_AMBIGUITY", flush=True)
        print(f"      Reason: {reason}", flush=True)
        return node
    else:
        print(f"      ✔ TRUE AMBIGUITY — keeping as-is", flush=True)
        print(f"      Reason: {reason}", flush=True)
        return node


def _append_prior_turns(lines: List[str], node: Dict[str, Any], content_prefix: str) -> None:
    """Append a node's shared prior-context block (Step 2a) as Q/A pairs.

    Prior turns are branch-independent and stored once on the relation root, so
    this is called only at the root, not per branch.
    """
    prior_turns = node.get("prior_turns")
    if not isinstance(prior_turns, list) or not prior_turns:
        return
    i = 0
    pair_idx = 0
    while i + 1 < len(prior_turns):
        pair_idx += 1
        q = prior_turns[i].get("text", "") if isinstance(prior_turns[i], dict) else ""
        a = prior_turns[i + 1].get("text", "") if isinstance(prior_turns[i + 1], dict) else ""
        lines.append(f'{content_prefix}├── 📜 Prior {pair_idx} Q: "{q}"')
        lines.append(f'{content_prefix}├── 📜 Prior {pair_idx} A: "{a}"')
        i += 2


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
                lines.append(f'{prefix}    └── 🔎 Clarification: "{cq}"')
            # Prior context turns are branch-independent — render the single
            # shared block once here, under the relation root, not per branch.
            _append_prior_turns(lines, n, prefix + "        ")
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


def generate_full_visualization(story_id: str, tree_data: Dict[str, Any]) -> str:
    story_tree = tree_data.get(story_id, tree_data)
    lines = [f"root: {story_id}"]
    for relation_name, relation_node in story_tree.items():
        lines.append(generate_relation_viz(relation_name, relation_node))
        lines.append("")
    return "\n".join(lines) + "\n"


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

    # Prior turns are a branch-independent shared block on the relation root.
    # Splice them in front once, before the ambiguous segment.
    prior_turns = node.get("prior_turns") or []
    if isinstance(prior_turns, list) and prior_turns:
        history = list(prior_turns) + list(history)

    cq = node.get("clarification_question", "")
    if cq:
        current = history + [{"speaker": "assistant", "text": cq}]
    else:
        current = history[:]

    if node.get("ambiguous") is False:
        # Always emit the assistant turn so the dataset matches the viz and the
        # turn count is stable. Use "N/A" as a sentinel when the leaf lost its
        # final_answer_text (Step 3's guard should normally prevent this).
        fa_text = node.get("final_answer_text") or "N/A"
        current = current + [{"speaker": "assistant", "text": fa_text}]
        dialogues.append(current)
        return dialogues

    for key, child in node.get("user", {}).items():
        reply = child.get("user_reply", key)
        # Prior turns (if any) were already spliced into `current` at the top of
        # this call via `history`, so the dataset matches the viz layout.
        child_history = list(current) + [{"speaker": "user", "text": reply}]
        dialogues.extend(tree_to_dialogues(story_id, relation_name, child, child_history))

    return dialogues


def build_nested_record(
    story_id: str,
    relation_name: str,
    node: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Build one nested training record for a relation root.

    Schema:
        {
          "story_id": str,
          "target_relation": str,
          "ambiguous": true,
          "ambiguous_user_question": str,        # the user turn flagged ambiguous
          "clarification_question": str,         # assistant's clarification
          "branches": [ <branch>, ... ]
        }

    Branch schema (leaf):
        {
          "reply": str,
          "ambiguous": false,
          "final_answer": str,
          "prior_turns": [{"speaker": ..., "text": ...}, ...]
        }

    Branch schema (nested ambiguity):
        {
          "reply": str,
          "ambiguous": true,
          "clarification_question": str,
          "prior_turns": [...],
          "branches": [ ... ]                    # recursive
        }

    Returns ``None`` for non-ambiguous roots (a single-answer "relation" isn't
    a training target).
    """
    if not isinstance(node, dict) or not node.get("ambiguous"):
        return None

    # Prior turns are a branch-independent shared block on the relation root.
    # Attach the single block to each first-level branch so the flat training
    # record stays self-contained per branch (Abg-CoQA-shaped). Deeper nested
    # branches carry no prior turns (root-only).
    root_prior = node.get("prior_turns") or []
    if not isinstance(root_prior, list):
        root_prior = []

    return {
        "story_id": story_id,
        "target_relation": relation_name,
        "ambiguous": True,
        "ambiguous_user_question": str(node.get("initial_question", "") or "").strip(),
        "clarification_question": str(node.get("clarification_question", "") or "").strip(),
        "branches": [
            _build_branch(option_key, child_node, root_prior)
            for option_key, child_node in (node.get("user") or {}).items()
        ],
    }


def _build_branch(
    option_key: str,
    child_node: Dict[str, Any],
    prior_turns: Optional[List[Dict]] = None,
) -> Dict[str, Any]:
    prior_turns = prior_turns if isinstance(prior_turns, list) else []
    if not isinstance(child_node, dict):
        return {
            "reply": option_key,
            "ambiguous": False,
            "final_answer": "",
            "prior_turns": prior_turns,
        }
    reply = str(child_node.get("user_reply", option_key) or option_key).strip()
    if child_node.get("ambiguous"):
        return {
            "reply": reply,
            "ambiguous": True,
            "clarification_question": str(child_node.get("clarification_question", "") or "").strip(),
            "prior_turns": prior_turns,
            "branches": [
                _build_branch(k, c)
                for k, c in (child_node.get("user") or {}).items()
            ],
        }
    return {
        "reply": reply,
        "ambiguous": False,
        "final_answer": str(child_node.get("final_answer_text", "") or "").strip(),
        "prior_turns": prior_turns,
    }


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

    dropped_relations: List[str] = []
    for rel_name in relations:
        print(f"\n  ── Relation: {rel_name} ──", flush=True)
        original_node = deepcopy(story_tree[rel_name])
        collapsed_node = walk_and_collapse(original_node, model, story_text, rel_name)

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
            print(f"  ✔ {collapses_here} node(s) collapsed in {rel_name}", flush=True)
        else:
            print(f"  ✔ No false positives in {rel_name}", flush=True)

        # If the relation's *root* collapsed to a single non-ambiguous answer, it
        # carries no clarification value — drop it entirely so the tree and viz
        # match the dataset (build_nested_record already skips non-ambiguous roots).
        if not collapsed_node.get("ambiguous"):
            dropped_relations.append(rel_name)
            print(
                f"  ⊘ Dropping '{rel_name}': root collapsed to a single answer "
                f"(no ambiguity left to clarify)",
                flush=True,
            )
            continue

        collapsed_tree[rel_name] = collapsed_node

    if dropped_relations:
        print(
            f"\n  Dropped {len(dropped_relations)} non-ambiguous relation(s): "
            f"{dropped_relations}",
            flush=True,
        )

    print(f"\nSaving results ({total_collapses} total collapses)", flush=True)

    output_data = {story_id: collapsed_tree}
    save_json(output_data, output_tree_path)
    print(f"  Tree saved: {output_tree_path}", flush=True)

    viz_text = generate_full_visualization(story_id, output_data)
    output_viz_path.parent.mkdir(parents=True, exist_ok=True)
    output_viz_path.write_text(viz_text, encoding="utf-8")
    print(f"  Visualization saved: {output_viz_path}", flush=True)

    # Build one nested training record per ambiguous relation. Non-ambiguous
    # roots (single-answer relations that survived earlier filters) are skipped
    # because they're not a meaningful training target.
    all_dataset_records: List[Dict[str, Any]] = []
    for rel_name, rel_node in collapsed_tree.items():
        record = build_nested_record(story_id, rel_name, rel_node)
        if record is not None:
            all_dataset_records.append(record)
    save_json(all_dataset_records, output_dataset_path)
    print(
        f"  Dataset saved (nested format, {len(all_dataset_records)} record(s)): "
        f"{output_dataset_path}",
        flush=True,
    )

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

    parser = argparse.ArgumentParser(description="Collapse false-positive ambiguity nodes — v2 (adds OpenRouter)")
    parser.add_argument("--story-id", default=None)
    parser.add_argument("--story-ids", default=None)
    parser.add_argument("--dotenv-path", default=None)
    parser.add_argument("--gemini-api-key", default=None)
    parser.add_argument("--groq-api-key", default=None)
    parser.add_argument("--groq-model", default=None)
    parser.add_argument("--openrouter-api-key", default=None, help="OpenRouter API key")
    parser.add_argument("--openrouter-model", default=None, help="OpenRouter model override")
    parser.add_argument("--model", default=DEFAULT_GEMINI_PRO_MODEL)
    parser.add_argument("--coqa-path", type=Path, default=DEFAULT_COQA_PATH)
    args = parser.parse_args()

    story_ids = parse_story_ids(args.story_id, args.story_ids)
    if not story_ids:
        raise ValueError("Provide --story-id or --story-ids.")

    print(f"Starting collapse_false_positives_v2", flush=True)
    print(f"Story IDs : {story_ids}", flush=True)
    print(f"Model     : {args.model}", flush=True)

    print(f"[1/3] Resolving LLM configuration", flush=True)

    gemini_api_key: Optional[str] = None
    try:
        gemini_api_key = resolve_gemini_api_key(args.gemini_api_key, args.dotenv_path)
        print("Gemini API key configured", flush=True)
    except ValueError as exc:
        print(f"Gemini unavailable: {exc}", flush=True)

    groq_api_keys: List[str] = []
    groq_models: List[str] = []
    try:
        groq_api_keys = resolve_groq_api_keys(args.groq_api_key, args.dotenv_path)
        groq_models = resolve_groq_model_candidates(args.groq_model, args.dotenv_path)
        print(f"GROQ fallback ready with {len(groq_api_keys)} key(s)", flush=True)
    except ValueError as exc:
        print(f"GROQ fallback disabled: {exc}", flush=True)

    openrouter_api_keys: List[str] = []
    openrouter_models: List[str] = []
    try:
        openrouter_api_keys = resolve_openrouter_api_keys(args.openrouter_api_key, args.dotenv_path)
        openrouter_models = resolve_openrouter_model_candidates(args.openrouter_model, args.dotenv_path)
        print(f"OpenRouter fallback ready with {len(openrouter_api_keys)} key(s) → {openrouter_models}", flush=True)
    except ValueError as exc:
        print(f"OpenRouter fallback disabled: {exc}", flush=True)

    model = build_llm_client(
        gemini_api_key=gemini_api_key,
        gemini_model_name=args.model,
        groq_api_keys=groq_api_keys,
        groq_models=groq_models,
        openrouter_api_keys=openrouter_api_keys,
        openrouter_models=openrouter_models,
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
