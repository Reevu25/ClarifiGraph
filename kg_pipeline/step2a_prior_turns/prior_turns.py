"""Generate unambiguous Q/A turns for an ancestor edge path using the LLM."""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .ancestor_path import ContextEdge


DialogueTurn = Dict[str, str]


PRIOR_QUESTION_TEMPLATE = """
You are a dataset generation system.
Your task is to generate ONLY a single unambiguous user question about one specific fact.

Context (story):
{story}

Fact to ask about:
- Subject: {source}
- Relation: {relation}
- Object: {target}

Task:
Generate the natural, human-like question a user would ask to learn this single fact from the story.

Strict requirements:
- The question MUST be unambiguous (one clear answer from the story).
- The question MUST contain EXACTLY ONE question mark (?).
- The question mark MUST be the FINAL character of the output.
- The question MUST clearly refer to the subject "{source}".
- The question MUST be short, simple, and natural.
- Do NOT mention the story or the relation name verbatim — infer what {relation} means.
- Do NOT use quotation marks.
- Do NOT add explanations or commentary.

Output rules:
- Output ONLY the question text.
- One sentence only.
- English only.
"""


PRIOR_ANSWER_TEMPLATE = """
You are a dataset generation system.
Your task is to generate ONLY a short, factual answer to a specific question.

Context (story):
{story}

Question:
"{question}"

Fact to answer with:
- Subject: {source}
- Relation: {relation}
- Object: {target}

Task:
Generate a short, natural, human-like assistant answer that conveys this single fact.

Strict requirements:
- The answer MUST be unambiguous and grounded in the story.
- The answer MUST mention "{target}" (the object of the fact).
- The answer MUST be one short sentence.
- Do NOT introduce new entities not in the fact.
- Do NOT mention the relation name verbatim — phrase it naturally.
- Do NOT use quotation marks.
- Do NOT add commentary or explanations.

Output rules:
- Output ONLY the answer text.
- One sentence only.
- English only.
"""


PRIOR_QA_TEMPLATE = """
You are a dataset generation system.
Generate ONE unambiguous user question and the assistant's short factual answer about a single fact.

Context (story):
{story}

Fact:
- Subject: {source}
- Relation: {relation}
- Object: {target}

Requirements for the question:
- Unambiguous (one clear answer from the story).
- Contains EXACTLY ONE question mark, as the final character.
- Clearly refers to the subject "{source}".
- Short, simple, natural. No quotation marks. Do not mention the relation name verbatim.

Requirements for the answer:
- Grounded in the story.
- Mentions "{target}".
- One short natural sentence. No quotation marks. Do not mention the relation name verbatim.

Output format:
Return ONLY a single JSON object on one line with exactly these two keys, no commentary, no markdown fences:
{{"question": "...", "answer": "..."}}
"""


def _clean(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^\s*[\"']|[\"']\s*$", "", text)
    return text.strip()


def _ask_llm(llm_client: Any, prompt: str, label: str) -> str:
    if hasattr(llm_client, "generate_text"):
        return llm_client.generate_text(prompt, label=label)
    response = llm_client.generate_content(prompt)
    return getattr(response, "text", str(response))


def generate_prior_turns_for_relation(
    llm_client: Any,
    story_text: str,
    edges: List[ContextEdge],
) -> Tuple[List[DialogueTurn], List[Dict[str, str]]]:
    """Generate ``2 * len(edges)`` dialogue turns (Q + A per edge).

    Returns ``(turns, edge_records)``:
      * ``turns`` is a flat list of {speaker, text} ready to prepend to a dialogue.
      * ``edge_records`` is metadata describing each ancestor edge used, so it can
        be saved alongside the dialogue for traceability.
    """
    turns: List[DialogueTurn] = []
    edge_records: List[Dict[str, str]] = []

    for idx, (source, relation, target) in enumerate(edges, start=1):
        qa_prompt = PRIOR_QA_TEMPLATE.format(
            story=story_text, source=source, relation=relation, target=target,
        )
        raw = _ask_llm(llm_client, qa_prompt, label=f"[2a:{idx}] Prior Q+A ({relation})")
        question, answer = _parse_qa_or_fallback(
            raw, llm_client, story_text, source, relation, target, idx,
        )

        turns.append({"speaker": "user", "text": question})
        turns.append({"speaker": "assistant", "text": answer})
        edge_records.append({
            "source": source,
            "relation": relation,
            "target": target,
            "question": question,
            "answer": answer,
        })

    return turns, edge_records


def _parse_qa_or_fallback(
    raw: str,
    llm_client: Any,
    story_text: str,
    source: str,
    relation: str,
    target: str,
    idx: int,
) -> Tuple[str, str]:
    """Parse a ``{"question": ..., "answer": ...}`` JSON payload.

    Falls back to the legacy two-call protocol if parsing fails, so a model
    that ignores the JSON instruction still produces usable turns.
    """
    parsed = _extract_qa_json(raw)
    if parsed is not None:
        q, a = parsed
        if q and a:
            return _clean(q), _clean(a)

    q_prompt = PRIOR_QUESTION_TEMPLATE.format(
        story=story_text, source=source, relation=relation, target=target,
    )
    question = _clean(_ask_llm(llm_client, q_prompt, label=f"[2a:{idx}] Prior Q fallback ({relation})"))
    a_prompt = PRIOR_ANSWER_TEMPLATE.format(
        story=story_text, question=question, source=source, relation=relation, target=target,
    )
    answer = _clean(_ask_llm(llm_client, a_prompt, label=f"[2a:{idx}] Prior A fallback ({relation})"))
    return question, answer


def _extract_qa_json(text: str) -> Optional[Tuple[str, str]]:
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    # Strip optional ```json ... ``` fences.
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, re.DOTALL)
    if fence:
        stripped = fence.group(1).strip()
    # Find the first {...} payload.
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        obj = json.loads(stripped[start:end + 1])
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    q = obj.get("question")
    a = obj.get("answer")
    if isinstance(q, str) and isinstance(a, str):
        return q, a
    return None
