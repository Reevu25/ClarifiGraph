"""Step 3' — the genuine-unambiguity judge, the INVERSE of
`kg_pipeline.step2a_prior_turns.judge_contextual_ambiguity`.

That judge confirms an opening question stays *ambiguous* after the prior turns.
This one confirms the opposite: given story + prior turns + query, is there
**exactly one** reasonable referent (so the question is genuinely unambiguous),
or could it still point at two or more distinct entities?

* intrinsic — the query should have one referent with no serious competitor.
* context-resolved — the prior turns must single out exactly one of the
  competing subjects; if two remain plausible, the item is NOT unambiguous.

Verdict ``"unambiguous"`` → keep; ``"ambiguous"`` → drop. **Strict by design**:
any parse/LLM failure returns *ambiguous* (drop), so what ships is
LLM-confirmed unambiguous — the opposite default from the ambiguous pipeline,
because here precision of the gold set matters more than recall.
"""

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

DialogueTurn = Dict[str, str]


JUDGE_TEMPLATE = """
You are a dataset quality judge for a clarification-dialogue system.

Below are PRIOR conversation turns and then a NEW user question. The question is
SUPPOSED to be genuinely UNAMBIGUOUS: given the story and the prior turns, a
reader should be able to identify exactly ONE intended referent and answer
directly, with no need to ask the user which thing they mean.

Story (for grounding):
{story}

Prior conversation turns:
{prior_block}

New user question:
{question}
{subjects_section}
Answer "ambiguous" (NOT acceptable) if ANY of these hold:
1. The question could reasonably refer to TWO OR MORE distinct entities in the
   story, and nothing (story or prior turns) picks one.
2. It uses a pronoun/definite phrase whose antecedent is NOT clearly fixed by the
   prior turns, so the referent is genuinely unclear.
3. (If competing subjects are listed) the prior turns do NOT single out exactly
   one of them — two or more remain plausible.

Answer "unambiguous" only if there is exactly ONE reasonable referent and the
question can be answered directly.

Be strict: if you are unsure whether a reader could pick the single intended
referent, answer "ambiguous".

Output ONLY a JSON object on one line, no commentary, no markdown fences:
{{"verdict": "unambiguous" | "ambiguous", "reason": "<one short sentence>"}}
"""


def _ask_llm(llm_client: Any, prompt: str, label: str) -> str:
    if hasattr(llm_client, "generate_text"):
        return llm_client.generate_text(prompt, label=label)
    response = llm_client.generate_content(prompt)
    return getattr(response, "text", str(response))


def _format_prior_block(turns: List[DialogueTurn]) -> str:
    lines = []
    for t in turns:
        if not isinstance(t, dict):
            continue
        role = "User" if str(t.get("speaker", "")).lower() == "user" else "Assistant"
        lines.append(f"{role}: {str(t.get('text', '')).strip()}")
    return "\n".join(lines) if lines else "(none)"


def _subjects_section(competing_subjects: Iterable[str]) -> str:
    subs = [s for s in competing_subjects if isinstance(s, str) and s.strip()]
    if not subs:
        return "\n"
    block = "\n".join(f"- {s}" for s in subs)
    return (
        "\nCompeting subjects the prior turns must resolve BETWEEN "
        "(exactly one should remain):\n" + block + "\n"
    )


def _parse_verdict(text: str) -> Optional[Tuple[bool, str]]:
    """Parse -> (is_unambiguous, reason)."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, re.DOTALL)
    if fence:
        stripped = fence.group(1).strip()
    start, end = stripped.find("{"), stripped.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        obj = json.loads(stripped[start:end + 1])
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    verdict = str(obj.get("verdict", "")).strip().lower()
    reason = str(obj.get("reason", "")).strip()
    if verdict == "unambiguous":
        return True, reason or "single clear referent"
    if verdict == "ambiguous":
        return False, reason or "referent not uniquely fixed"
    return None


def judge_genuine_unambiguity(
    llm_client: Any,
    story_text: str,
    prior_turns: List[DialogueTurn],
    query: str,
    competing_subjects: Iterable[str] = (),
) -> Tuple[bool, str]:
    """Return ``(is_unambiguous, reason)``. Strict: any failure → ``(False, ...)``."""
    if not str(query).strip():
        return False, "empty query"
    prompt = JUDGE_TEMPLATE.format(
        story=story_text,
        prior_block=_format_prior_block(prior_turns),
        question=str(query).strip(),
        subjects_section=_subjects_section(competing_subjects),
    )
    try:
        raw = _ask_llm(llm_client, prompt, label="[3':judge] Genuine unambiguity")
    except Exception:
        return False, "judge call failed — dropped (strict default)"
    parsed = _parse_verdict(raw)
    if parsed is None:
        return False, "judge response unparseable — dropped (strict default)"
    return parsed
