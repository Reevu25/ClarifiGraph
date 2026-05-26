"""
Option B: Fully independent LLM baseline.

The LLM receives ONLY the story text and must:
  1. Discover which aspects of the story are potentially ambiguous
  2. Generate ambiguous questions for each discovered relation
  3. Build the full clarification tree recursively

NO knowledge graph or ground truth relation names are used as input.
This is intended as a comparison baseline against the pipeline method.

Usage (as module):
  python -m ambiguity_clarification_pipeline.llm_pipeline.option_b.generate_direct_llm_response --storyID 5238
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from ...config import (
    DEFAULT_COQA_PATH,
    LLM_DIRECT_TREES_DIR,
    LLM_DIRECT_VIZ_DIR,
)
from ...shared.env_utils import resolve_groq_api_keys, resolve_groq_model_candidates
from ...shared.groq_client import GroqLLMClient
from ...shared.json_utils import load_json, parse_first_json_object
from ...shared.tree_visualization import write_visualization


RETRY_LOOPS = 3
TRIMMED_CHAT = False
MAX_HISTORY_PROMPT_CHARS = 7000
MAX_HISTORY_PROMPT_TURNS = 18

_client: Optional[GroqLLMClient] = None
_verbose: bool = True


def log(message: str) -> None:
    if _verbose:
        print(message, flush=True)


def set_verbose(enabled: bool) -> None:
    global _verbose
    _verbose = enabled


def set_trimmed_chat(enabled: bool) -> None:
    global TRIMMED_CHAT
    TRIMMED_CHAT = enabled


def init_client(api_keys: List[str], models: List[str]) -> None:
    global _client
    _client = GroqLLMClient(api_keys=api_keys, models=models, verbose=_verbose)


def llm_output(prompt: str, model_name: Optional[str] = None) -> str:
    if _client is None:
        raise RuntimeError("GROQ client not initialized. Call init_client() first.")
    return _client.call(prompt, model_name=model_name)


# ── JSON parsing ──────────────────────────────────────────────────────────────

def normalize_decision_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    ambiguous = bool(payload.get("ambiguous", False))
    if ambiguous:
        options = payload.get("clarificationOptions") or payload.get("clarification_options") or []
        if isinstance(options, str):
            options = [options]
        clean_options = [str(o).strip() for o in options if str(o).strip()]
        return {"ambiguous": True, "clarificationOptions": clean_options}

    final_answers = payload.get("FinalAnswer") or []
    if isinstance(final_answers, str):
        final_answers = [final_answers]
    clean_answers = [str(a).strip() for a in final_answers if str(a).strip()]
    return {"ambiguous": False, "FinalAnswer": clean_answers}


# ── Relation Discovery (Option B Core) ────────────────────────────────────────

def discover_relations(story: str, model_name: Optional[str] = None) -> List[str]:
    """Ask the LLM to discover ambiguous relations from the story alone."""
    prompt = f"""You are analyzing a story to identify all aspects where a reader's question could be ambiguous.

STORY:
{story}

TASK: Read this story carefully. Identify all semantic RELATION TYPES where a user question would be ambiguous because the story mentions multiple entities for that relation.

For example:
- If the story mentions multiple people who are related to each other -> "RELATED_TO"
- If the story mentions multiple locations -> "LOCATED_IN"
- If multiple people attended something -> "ATTENDED"
- If events were held at different places -> "HELD_AT"
- If someone works at multiple places -> "WORKS_AT"
- If something was founded by multiple people -> "FOUNDED_BY"

Rules:
- Only include relations where there are genuinely 2+ possible entities in the story
- Use SHORT, UPPERCASE relation names with underscores (e.g., RELATED_TO, LOCATED_IN, ATTENDED)
- Do NOT invent relations that aren't supported by the story
- Each relation should represent a DIFFERENT type of question a user might ask

Return a JSON object with a "relations" key containing a list of relation name strings:

```json
{{
  "relations": ["RELATION_1", "RELATION_2", "RELATION_3"]
}}
```
"""

    result = parse_first_json_object(llm_output(prompt, model_name=model_name))
    relations = result.get("relations", [])

    if not isinstance(relations, list):
        raise ValueError(f"Expected 'relations' to be a list, got: {type(relations).__name__}")

    clean_relations = [str(r).strip().upper() for r in relations if str(r).strip()]
    if not clean_relations:
        raise ValueError("LLM did not discover any ambiguous relations in the story.")

    return clean_relations


# ── Question Generation ───────────────────────────────────────────────────────

def get_question(relation_name: str, story: str, model_name: Optional[str] = None) -> str:
    prompt = f"""You are creating deliberately ambiguous questions for a clarification dataset.

STORY:
{story}

RELATION: {relation_name}

TASK: Generate ONE short, ambiguous question about this story related to "{relation_name}".

REQUIREMENTS:
1. The question MUST be answerable in multiple ways based on the story — it should have 2+ possible interpretations
2. Keep it short and conversational (under 15 words)
3. Use vague references — pronouns like "it", "they", "that" are ENCOURAGED to maximize ambiguity
4. The question should be impossible to answer without asking "which one do you mean?"
5. Think about what aspects of "{relation_name}" in this story have MULTIPLE possible subjects or objects

STRATEGY: To maximize ambiguity, ask about "{relation_name}" in a way that could apply to multiple entities, events, or facts in the story. The MORE possible interpretations, the better.

Return ONLY:
```json
{{
  "question": "your question here"
}}
```
"""

    payload = parse_first_json_object(llm_output(prompt, model_name=model_name))
    question = str(payload.get("question", "")).strip()
    if not question:
        raise ValueError(f"Question generation failed for relation '{relation_name}'.")
    return question


# ── Ambiguity Detection ───────────────────────────────────────────────────────

AMBIGUOUS_ANSWER_FORMAT = """
```json
{
    "ambiguous": true,
    "clarificationOptions": ["Entity1", "Entity2", "Entity3"]
}
```

ambiguous: Set to true if the question could refer to multiple entities or answers in the story
clarificationOptions: List of entity names from the story that could clarify the question
"""

UNAMBIGUOUS_ANSWER_FORMAT = """
```json
{
    "ambiguous": false,
    "FinalAnswer": ["answer1", "answer2"]
}
```

ambiguous: Set to false if the question can be answered definitively
FinalAnswer: List of all answers to the user's question
"""


def get_model_response(question: str, story: str, model_name: Optional[str] = None) -> Dict[str, Any]:
    prompt = f"""You are a question-answering system that detects ambiguity in a MULTI-TURN conversation.

STORY:
{story}

USER QUESTION:
{question}

TASK: Can this question be answered with a single, definitive answer based on the story? Or could it refer to multiple different entities, events, or facts?

CRITICAL RULES FOR DEPTH:
- You are building a MULTI-TURN clarification tree, NOT a one-shot answer
- When listing clarification options, choose the BROADEST level of ambiguity FIRST
  - Example: If "What office was held?" could refer to Paul Ryan or Joe Biden, list ["Paul Ryan", "Joe Biden"] — NOT ["President", "Vice President", "Representative"]
  - The idea: after the user picks "Paul Ryan", FURTHER ambiguity may remain (e.g., which role of Paul Ryan?)
- Keep clarification options to 2-4 high-level entity groups when possible
- Do NOT resolve everything in one step — prefer grouping entities by PERSON, PARTY, or EVENT first
- Only mark as unambiguous if there is truly exactly ONE possible answer

General Rules:
- Only consider entities and facts ACTUALLY MENTIONED in the story
- A question is ambiguous if 2+ entities in the story could be the answer
- Clarification options must be actual entity names from the story
- Final answers must be actual entity names or facts from the story

If AMBIGUOUS (needs clarification), return:
{AMBIGUOUS_ANSWER_FORMAT}

If UNAMBIGUOUS (can be answered directly), return:
{UNAMBIGUOUS_ANSWER_FORMAT}

Return ONLY valid JSON inside triple backticks. No explanation.
"""

    payload = parse_first_json_object(llm_output(prompt, model_name=model_name))
    return normalize_decision_payload(payload)


def format_chat_history_for_prompt(chat_history: List[Dict[str, str]]) -> str:
    if not chat_history:
        return "(no prior turns)"

    if not TRIMMED_CHAT:
        return "\n".join(f"{turn['role']}: {turn['content']}" for turn in chat_history)

    selected: List[Dict[str, str]] = []
    total_chars = 0
    for turn in reversed(chat_history[-MAX_HISTORY_PROMPT_TURNS:]):
        turn_text = f"{turn['role']}: {turn['content']}\n"
        if selected and total_chars + len(turn_text) > MAX_HISTORY_PROMPT_CHARS:
            break
        selected.append(turn)
        total_chars += len(turn_text)

    selected.reverse()
    lines = [f"{turn['role']}: {turn['content']}" for turn in selected]
    if len(selected) < len(chat_history):
        lines.insert(0, "[Earlier conversation omitted to stay within context limits.]")
    return "\n".join(lines)


def get_model_history_response(
    chat_history: List[Dict[str, str]],
    story: str,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    history_text = format_chat_history_for_prompt(chat_history)
    prompt = f"""You are a clarification system tracking a MULTI-TURN conversation. Your goal is to build DEEP disambiguation trees.

STORY:
{story}

CONVERSATION SO FAR:
{history_text}
"""

    prompt += f"""
TASK: The user just provided a clarification. You MUST actively search for REMAINING NESTED AMBIGUITY.

STEP-BY-STEP REASONING:
1. Given the user's latest reply, narrow the scope to the entity/entities they specified
2. Within that narrowed scope, CHECK: are there still 2+ possible sub-entities, related entities, or interpretations in the story?
3. If YES → return ambiguous with the NEW, DEEPER clarification options
4. If NO (truly only one possible answer remains) → return the final answer

CRITICAL RULES FOR MULTI-TURN DEPTH:
- Do NOT immediately resolve to a final answer unless there is truly ONLY ONE possibility left
- After the user picks an entity (e.g., "Paul Ryan"), check if WITHIN that entity's context there are still multiple related facts, roles, or connections in the story
  - Example: User picks "Paul Ryan" for HELD_OFFICE → but Paul Ryan could be the Representative OR connected to Mitt Romney as running mate → still ambiguous!
- Each round of clarification should narrow the scope further, creating a TREE of depth 2, 3, or more
- New clarification options MUST be different from options already asked about
- Clarification options should be actual entity names from the story

If still AMBIGUOUS (nested ambiguity remains), return:
{AMBIGUOUS_ANSWER_FORMAT}

If now UNAMBIGUOUS (truly only one answer), return:
{UNAMBIGUOUS_ANSWER_FORMAT}

Return ONLY valid JSON inside triple backticks. No explanation.
"""

    payload = parse_first_json_object(llm_output(prompt, model_name=model_name))
    return normalize_decision_payload(payload)


# ── Tree Building Helpers ─────────────────────────────────────────────────────

def make_clarification_query(clarification_options: List[str]) -> str:
    if len(clarification_options) == 0:
        return "Could you clarify what you're referring to?"
    if len(clarification_options) == 1:
        return f"Could you clarify what you're referring to? Are you asking about {clarification_options[0]}?"
    if len(clarification_options) == 2:
        return f"Could you specify which one you mean: {clarification_options[0]} or {clarification_options[1]}?"
    options_str = ", ".join(clarification_options[:-1]) + f", or {clarification_options[-1]}"
    return f"Which of these are you referring to: {options_str}?"


def make_user_clarification_query(option: str) -> str:
    return f"I meant {option}"


def pair_with_relation(values: List[str], relation_name: str) -> List[List[str]]:
    return [[value, relation_name] for value in values]


def build_final_answer_text(values: List[str], relation_name: str) -> str:
    if not values:
        return f"No answer found for {relation_name}"
    if len(values) == 1:
        return f"The answer is {values[0]}"
    if len(values) == 2:
        return f"The answers are {values[0]} and {values[1]}"
    return f"The answers are {', '.join(values[:-1])}, and {values[-1]}"


def resolve_recursive_node(
    chat_history: List[Dict[str, str]],
    story: str,
    relation_name: str,
    previous_options: List[str],
    user_reply: str,
    model_name: Optional[str],
) -> Dict[str, Any]:
    model_response = get_model_history_response(chat_history, story, model_name=model_name)

    if model_response["ambiguous"] is False:
        final_answers = model_response.get("FinalAnswer", [])
        return {
            "user_reply": user_reply,
            "ambiguous": False,
            "final_answer_text": build_final_answer_text(final_answers, relation_name),
            "FinalAnswer": pair_with_relation(final_answers, relation_name),
        }

    options = model_response.get("clarificationOptions", [])

    if options == previous_options:
        for _ in range(RETRY_LOOPS):
            model_response = get_model_history_response(chat_history, story, model_name=model_name)
            options = model_response.get("clarificationOptions", [])
            if options != previous_options:
                break

    if options == previous_options:
        return {
            "user_reply": user_reply,
            "ambiguous": True,
            "clarification_options": pair_with_relation(options, relation_name),
            "clarification_question": make_clarification_query(options),
            "user": {},
        }

    clarification_question = make_clarification_query(options)
    node: Dict[str, Any] = {
        "user_reply": user_reply,
        "ambiguous": True,
        "clarification_options": pair_with_relation(options, relation_name),
        "clarification_question": clarification_question,
        "user": {},
    }

    chat_history.append({"role": "assistant", "content": clarification_question})
    for option in options:
        option_user_reply = make_user_clarification_query(option)
        chat_history.append({"role": "user", "content": option_user_reply})
        node["user"][option] = resolve_recursive_node(
            chat_history=chat_history,
            story=story,
            relation_name=relation_name,
            previous_options=options,
            user_reply=option_user_reply,
            model_name=model_name,
        )
        chat_history.pop()
    chat_history.pop()

    return node


# ── Main Tree Generation ──────────────────────────────────────────────────────

def generate_ambiguity_tree_direct(
    story_id: str,
    story_text: str,
    model_name: Optional[str],
) -> Dict[str, Any]:
    """Build ambiguity tree from story alone — no ground truth needed."""

    log(f"\n[DISCOVERY] Asking LLM to discover ambiguous relations in story {story_id}...")
    discovered_relations = discover_relations(story_text, model_name=model_name)
    log(f"[DISCOVERY] Found {len(discovered_relations)} relations: {discovered_relations}")

    final_output: Dict[str, Any] = {story_id: {}}

    for relation_index, relation_name in enumerate(discovered_relations, start=1):
        log(f"\n[Relation {relation_index}/{len(discovered_relations)}] {relation_name}: generating initial question")
        initial_question = get_question(relation_name, story_text, model_name=model_name)
        log(f"[Relation {relation_index}/{len(discovered_relations)}] {relation_name}: evaluating ambiguity")
        model_response = get_model_response(initial_question, story_text, model_name=model_name)

        relation_node: Dict[str, Any] = {
            "ambiguous": bool(model_response["ambiguous"]),
            "initial_question": initial_question,
        }

        chat_history: List[Dict[str, str]] = [{"role": "user", "content": initial_question}]

        if model_response["ambiguous"] is False:
            final_answers = model_response.get("FinalAnswer", [])
            relation_node["final_answer_text"] = build_final_answer_text(final_answers, relation_name)
            relation_node["FinalAnswer"] = pair_with_relation(final_answers, relation_name)
            log(f"[Relation {relation_index}/{len(discovered_relations)}] {relation_name}: resolved without clarification")
        else:
            options = model_response.get("clarificationOptions", [])
            clarification_question = make_clarification_query(options)
            relation_node["clarification_options"] = pair_with_relation(options, "@@start")
            relation_node["clarification_question"] = clarification_question
            relation_node["user"] = {}
            log(f"[Relation {relation_index}/{len(discovered_relations)}] {relation_name}: ambiguous, {len(options)} top-level options")

            chat_history.append({"role": "assistant", "content": clarification_question})
            for option in options:
                user_reply = make_user_clarification_query(option)
                chat_history.append({"role": "user", "content": user_reply})
                relation_node["user"][option] = resolve_recursive_node(
                    chat_history=chat_history,
                    story=story_text,
                    relation_name=relation_name,
                    previous_options=options,
                    user_reply=user_reply,
                    model_name=model_name,
                )
                chat_history.pop()
            chat_history.pop()

        final_output[story_id][relation_name] = relation_node
        log(f"[Relation {relation_index}/{len(discovered_relations)}] {relation_name}: completed")

    return final_output


# ── Default paths ─────────────────────────────────────────────────────────────

def default_output_path(story_id: str) -> Path:
    return LLM_DIRECT_TREES_DIR / f"conversational_dataset_ambiguity_tree_{story_id}_llm_direct.json"


def default_visualization_path(story_id: str) -> Path:
    return LLM_DIRECT_VIZ_DIR / f"conversational_dataset_tree_visualization_{story_id}_llm_direct.txt"


def load_story_text_from_coqa(story_id: str, coqa_path: Path) -> str:
    coqa_json = load_json(coqa_path)
    entries = coqa_json.get("data", [])
    index = int(story_id)
    if index < 0 or index >= len(entries):
        raise IndexError(f"Story ID {story_id} out of CoQA bounds (0-{len(entries)-1})")
    story_text = entries[index].get("story", "")
    if not story_text.strip():
        raise ValueError(f"Story text at index {index} is empty.")
    return story_text


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Option B: Fully independent LLM baseline — discovers relations from story alone."
    )
    parser.add_argument("--storyID", required=True, help="Story ID")
    parser.add_argument(
        "--story",
        type=Path,
        default=None,
        help="Optional path to story text file. If omitted, auto-loaded from CoQA.",
    )
    parser.add_argument("--coqa-path", type=Path, default=DEFAULT_COQA_PATH)
    parser.add_argument("--model", type=str, default=None, help="Optional LLM model name override")
    parser.add_argument("--groq-api-key", type=str, default=None)
    parser.add_argument("--dotenv-path", type=str, default=None)
    parser.add_argument("--quiet", action="store_true", help="Suppress progress logs")
    parser.add_argument(
        "--trimmed_chat",
        action="store_true",
        help="Send a trimmed version of the prior chat history instead of the full conversation.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Explicit output JSON path.",
    )
    parser.add_argument(
        "--visualization-output",
        type=Path,
        default=None,
        help="Explicit tree visualization output path.",
    )
    args = parser.parse_args()
    story_id = str(args.storyID)

    model_candidates = resolve_groq_model_candidates(args.model, dotenv_path=args.dotenv_path)
    model_name = model_candidates[0]

    output_path = args.output or default_output_path(story_id)
    viz_path = args.visualization_output or default_visualization_path(story_id)

    if output_path.exists():
        print(f"Skipping story {story_id}: output already exists at {output_path}")
        print(f"Tree visualization target: {viz_path}")
        raise SystemExit(0)

    set_verbose(not args.quiet)
    set_trimmed_chat(args.trimmed_chat)

    log("=" * 60)
    log("  DIRECT LLM BASELINE (Option B)")
    log("  No knowledge graph. No ground truth relations.")
    log(f"  Story ID : {story_id}")
    log(f"  Models   : {model_candidates}")
    log("=" * 60)

    log("\n[1/4] Resolving GROQ API key(s)")
    resolved_api_keys = resolve_groq_api_keys(
        groq_api_key=args.groq_api_key,
        dotenv_path=args.dotenv_path,
    )
    init_client(resolved_api_keys, model_candidates)
    log(f"  API keys configured: {len(resolved_api_keys)}")

    log("\n[2/4] Loading story text")
    if args.story is not None:
        story = args.story.read_text(encoding="utf-8")
        story_source = args.story
    else:
        story = load_story_text_from_coqa(story_id, args.coqa_path)
        story_source = args.coqa_path
    log(f"  Source: {story_source}")
    log(f"  Length: {len(story)} chars")

    log("\n[3/4] Generating ambiguity tree (fully LLM-driven)")
    output = generate_ambiguity_tree_direct(
        story_id=story_id,
        story_text=story,
        model_name=model_name,
    )

    log("\n[4/4] Saving outputs")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)

    viz_path.parent.mkdir(parents=True, exist_ok=True)
    write_visualization(output, viz_path)

    discovered_count = len(output.get(story_id, {}))
    log("\n" + "=" * 60)
    log("  DIRECT LLM BASELINE COMPLETE")
    log(f"  Story              : {story_id}")
    log(f"  Relations found    : {discovered_count}")
    log(f"  Ambiguity tree     : {output_path}")
    log(f"  Tree visualization : {viz_path}")
    log("=" * 60)


if __name__ == "__main__":
    main()
