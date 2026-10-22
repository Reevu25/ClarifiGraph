"""LLM semantic judge for *contextual* ambiguity.

The structural guarantee in :func:`find_shared_context_edges` (no competing
subject is an edge endpoint) plus the ``_prior_turns_name_subject`` string check
only catch the case where a prior turn *names* a competing subject. They cannot
catch *indirect* resolution — e.g. a prior turn "What kind of jokes did the man
from Panama tell?" never writes "Pedro Mendez" but a reader still infers him, so
the opening question "what does the comedian perform?" is no longer ambiguous.

This judge closes that gap. Given the triple ``(prior_turns,
ambiguous_question, competing_subjects)`` (plus the story for grounding) it
decides whether ≥2 competing subjects remain plausible referents *after* the
prior turns, or whether the prior context singles one out.

It also catches a second, distinct failure the structural guards miss entirely:
**distractor capture**. The opening questions are phrased with demonstratives /
pronouns ("that film", "this book", "it"). When the prior turns establish a
single salient entity that is *not* one of the competing subjects (e.g. the
selector dumps two facts about "50/50" while the competing subjects are
"Contagion" / "Identity Thief"), ordinary coreference binds "that film" to that
prior entity — so the question is no longer ambiguous among the competing
subjects; it has been (mis)resolved onto the distractor, often one whose answer
the prior turns already gave. The judge treats this as ``"resolved"`` too, so the
relation degrades to K=0 rather than emitting a context-captured "ambiguous" turn.

Verdict ``"resolved"`` means the prior turns killed the ambiguity → the caller
should strip them (degrade to K=0), restoring a genuine turn-0 ambiguity rather
than emitting a contextually-answerable "ambiguous" turn.

Conservative by design: any parse/LLM failure returns *still ambiguous* so the
judge never silently drops genuine ambiguities (mirrors Step 2b's
"ambiguous unless explicitly told otherwise" default and Step 4's "when in
doubt, keep").
"""

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

DialogueTurn = Dict[str, str]


CONTEXT_AMBIGUITY_JUDGE_TEMPLATE = """
You are a dataset quality judge for a clarification-dialogue system.

A user is having a conversation. Below are the PRIOR conversation turns, then a
NEW user question. The new question is SUPPOSED to be ambiguous: it should refer,
without enough information to tell which, to any of several competing subjects
(listed). Your job: decide whether — AFTER the prior turns — the new question is
STILL genuinely ambiguous among those competing subjects, or whether the prior
turns have (directly or by coreference) already fixed its referent.

Story (for grounding only):
{story}

Prior conversation turns:
{prior_block}

New user question:
{question}

Competing subjects this question is meant to be ambiguous between:
{subjects_block}

Answer "resolved" (NOT ambiguous anymore) if ANY of these hold:
1. The prior turns clearly single out ONE of the competing subjects as the
   intended referent — by naming it, or by a unique attribute a reasonable reader
   would use to infer it.
2. The new question refers with a demonstrative or pronoun ("that film", "this
   book", "it", "that one", "the movie") whose most natural antecedent is a
   SPECIFIC entity mentioned in the PRIOR TURNS — EVEN IF that entity is NOT one
   of the competing subjects. Coreference then binds the question to that
   already-discussed entity, so asking the user to choose among the competing
   subjects is unmotivated and the question is not genuinely ambiguous.
3. The prior turns already gave the answer the new question asks for (about that
   captured entity), making the new question redundant.

Answer "ambiguous" only if, after the prior turns, the question's referring
expression could still point to TWO OR MORE of the competing subjects AND is NOT
pre-bound to any single entity from the prior turns.

Judge ONLY the effect of the PRIOR TURNS (plus ordinary coreference) — not whether
the story as a whole could disambiguate. Be conservative: if you are unsure,
answer "ambiguous".

Output ONLY a JSON object on one line, no commentary, no markdown fences:
{{"verdict": "ambiguous" | "resolved", "reason": "<one short sentence>"}}
"""


def _ask_llm(llm_client: Any, prompt: str, label: str) -> str:
    if hasattr(llm_client, "generate_text"):
        return llm_client.generate_text(prompt, label=label)
    response = llm_client.generate_content(prompt)
    return getattr(response, "text", str(response))


def _format_prior_block(prior_turns: List[DialogueTurn]) -> str:
    lines: List[str] = []
    for turn in prior_turns:
        if not isinstance(turn, dict):
            continue
        speaker = str(turn.get("speaker", "")).strip().lower()
        role = "User" if speaker == "user" else "Assistant"
        lines.append(f"{role}: {str(turn.get('text', '')).strip()}")
    return "\n".join(lines) if lines else "(none)"


def _format_subjects_block(competing_subjects: Iterable[str]) -> str:
    subjects = [s for s in competing_subjects if isinstance(s, str) and s.strip()]
    return "\n".join(f"- {s}" for s in subjects) if subjects else "(none)"


def _parse_verdict(text: str) -> Optional[Tuple[bool, str]]:
    """Parse ``{"verdict": ..., "reason": ...}`` → ``(still_ambiguous, reason)``."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, re.DOTALL)
    if fence:
        stripped = fence.group(1).strip()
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
    verdict = str(obj.get("verdict", "")).strip().lower()
    reason = str(obj.get("reason", "")).strip()
    if verdict == "resolved":
        return False, reason or "prior turns single out one subject"
    if verdict == "ambiguous":
        return True, reason or "multiple subjects remain plausible"
    return None


def judge_contextual_ambiguity(
    llm_client: Any,
    story_text: str,
    prior_turns: List[DialogueTurn],
    ambiguous_question: str,
    competing_subjects: Iterable[str],
) -> Tuple[bool, str]:
    """Return ``(still_ambiguous, reason)`` for the ambiguous turn given prior turns.

    ``still_ambiguous`` is ``True`` when ≥2 competing subjects remain plausible
    referents after the prior turns, ``False`` when the prior turns resolve the
    referent (caller should then strip the prior turns / degrade to K=0).

    Returns ``(True, ...)`` on any failure — never drops a genuine ambiguity on
    a malformed response.
    """
    subjects = [s for s in competing_subjects if isinstance(s, str) and s.strip()]
    if not prior_turns or len(subjects) < 2 or not str(ambiguous_question).strip():
        # Nothing to resolve against, or no real choice — leave as-is.
        return True, "no prior turns or <2 competing subjects"

    prompt = CONTEXT_AMBIGUITY_JUDGE_TEMPLATE.format(
        story=story_text,
        prior_block=_format_prior_block(prior_turns),
        question=str(ambiguous_question).strip(),
        subjects_block=_format_subjects_block(subjects),
    )
    try:
        raw = _ask_llm(llm_client, prompt, label="[2b:judge] Contextual ambiguity")
    except Exception:
        return True, "judge call failed — kept (conservative default)"

    parsed = _parse_verdict(raw)
    if parsed is None:
        return True, "judge response unparseable — kept (conservative default)"
    return parsed
