"""Step 2' — build one unambiguous dialogue record for a candidate.

Assembles: prior turns (pinning the subject) → an unambiguous opening query
(easy = names the subject; hard = anaphoric, referent fixed only by the priors)
→ a single direct answer (NO clarification). The output mirrors kg_pipeline's
collapsed-dataset schema (`ambiguous: false`) plus `flavor` / `difficulty` /
`gold`, so the existing tasks-builder and judge tooling read it unchanged.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from ..step1_unamb_selection.select import Candidate, Graph
from .context_edges import select_context_edges
from ...kg_pipeline.step2a_prior_turns.ancestor_path import ContextEdge
from ...kg_pipeline.step2a_prior_turns.prior_turns import generate_prior_turns_for_relation
from ...kg_pipeline.step2a_prior_turns.reverse_adjacency import build_reverse_graph

DialogueTurn = Dict[str, str]


QUERY_EASY_TEMPLATE = """
You are a dataset generation system.
Generate ONE natural user question whose single, unambiguous answer is the fact below.

Story (context):
{story}

Fact:
- Subject: {subject}
- Relation: {relation}
- Answer (object): {target}

Requirements:
- The question MUST name or clearly identify the subject "{subject}".
- Exactly ONE reasonable answer from the story (unambiguous).
- Exactly ONE question mark, as the final character.
- Short, natural, no quotation marks. Do not mention the relation name verbatim.
- Do NOT reveal the answer "{target}" in the question.

Output ONLY the question text. One sentence. English only.
"""


QUERY_HARD_TEMPLATE = """
You are a dataset generation system.
Generate ONE natural user follow-up question about the subject below, using a
pronoun or a short definite phrase (e.g. "it", "they", "that one", "the city")
to refer to the subject INSTEAD of naming it.

Prior conversation (the subject "{subject}" is the entity most recently discussed here):
{prior_block}

Story (context):
{story}

Fact the question should ask about:
- Subject (refer to it by pronoun/definite phrase, do NOT name it): {subject}
- Relation: {relation}
- Answer (object): {target}

Requirements:
- Refer to the subject anaphorically; a reader must rely on the PRIOR turns to
  know which entity is meant.
- Given the prior turns, there is exactly ONE reasonable referent (the subject).
- Exactly ONE question mark, as the final character.
- Short, natural, no quotation marks. Do not mention the relation name verbatim.
- Do NOT reveal the answer "{target}" in the question.

Output ONLY the question text. One sentence. English only.
"""


ANSWER_TEMPLATE = """
You are a dataset generation system.
Generate the assistant's short, direct answer to the question — no clarification,
no asking back, just the fact.

Story (context):
{story}

Question:
{question}

Fact to answer with:
- Subject: {subject}
- Relation: {relation}
- Object: {target}

Requirements:
- Directly answer the question in one short natural sentence.
- Grounded in the story; MUST convey "{target}".
- No quotation marks, no relation name verbatim, no commentary.

Output ONLY the answer text. One sentence. English only.
"""


def _ask_llm(llm_client: Any, prompt: str, label: str) -> str:
    if hasattr(llm_client, "generate_text"):
        return llm_client.generate_text(prompt, label=label)
    response = llm_client.generate_content(prompt)
    return getattr(response, "text", str(response))


def _clean(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^\s*[\"']|[\"']\s*$", "", text)
    return text.strip()


def _format_prior_block(turns: List[DialogueTurn]) -> str:
    lines = []
    for t in turns:
        if not isinstance(t, dict):
            continue
        role = "User" if str(t.get("speaker", "")).lower() == "user" else "Assistant"
        lines.append(f"{role}: {str(t.get('text', '')).strip()}")
    return "\n".join(lines) if lines else "(none)"


def _first_sentence_question(text: str) -> str:
    """Keep only up to the first question mark; ensure it ends with one."""
    text = _clean(text)
    if "?" in text:
        text = text[: text.index("?") + 1]
    elif text and not text.endswith("?"):
        text = text + "?"
    return text.strip()


def generate_dialogue_record(
    llm_client: Any,
    story_text: str,
    story_graph: Graph,
    candidate: Candidate,
    difficulty: str,
    prior_turns_k: int,
) -> Optional[Dict[str, Any]]:
    """Generate the full record for ``candidate`` at the given ``difficulty``.

    Returns ``None`` if prior-turn context can't be built for a *hard* item
    (an anaphoric query needs a pinning antecedent). ``easy`` items still get
    prior turns for multi-turn shape, but fall back gracefully if none exist.
    """
    reverse = build_reverse_graph(story_graph)
    from ..step1_unamb_selection.select import multi_source_relations

    edges: List[ContextEdge] = select_context_edges(
        forward_graph=story_graph,
        reverse_graph=reverse,
        subject=candidate.subject,
        competing_subjects=set(candidate.competing_subjects),
        k=max(1, prior_turns_k),
        exclude_relation=candidate.relation,
        multi_source=multi_source_relations(story_graph),
    )

    # A hard (anaphoric) query is only well-formed if the priors actually PIN the
    # subject — i.e. the subject is named in a prior-turn edge, so coreference has
    # a genuine antecedent. Filler edges about *other* entities don't pin it (the
    # anaphor would then resolve via world knowledge, not context, making gold
    # a2=yes wrong). If the subject can't be pinned, skip so the orchestrator
    # backfills a pinnable candidate at this slot.
    subject_pinned = any(
        (e[0] == candidate.subject or e[2] == candidate.subject) for e in edges
    )
    if difficulty == "hard" and not subject_pinned:
        return None

    prior_turns: List[DialogueTurn] = []
    edge_records: List[Dict[str, str]] = []
    if edges:
        prior_turns, edge_records = generate_prior_turns_for_relation(
            llm_client, story_text, edges
        )

    # Opening query.
    if difficulty == "hard":
        q_prompt = QUERY_HARD_TEMPLATE.format(
            story=story_text,
            subject=candidate.subject,
            relation=candidate.relation,
            target=candidate.target,
            prior_block=_format_prior_block(prior_turns),
        )
    else:
        q_prompt = QUERY_EASY_TEMPLATE.format(
            story=story_text,
            subject=candidate.subject,
            relation=candidate.relation,
            target=candidate.target,
        )
    query = _first_sentence_question(
        _ask_llm(llm_client, q_prompt, label=f"[2':q/{difficulty}] {candidate.relation}")
    )

    # Direct answer.
    a_prompt = ANSWER_TEMPLATE.format(
        story=story_text,
        question=query,
        subject=candidate.subject,
        relation=candidate.relation,
        target=candidate.target,
    )
    answer = _clean(_ask_llm(llm_client, a_prompt, label=f"[2':a] {candidate.relation}"))

    gold = {
        "a1": "unambiguous",
        "a2": "yes" if difficulty == "hard" else "no",
        "b1": "correct",
    }

    return {
        "story_id": candidate.story_id,
        "target_relation": candidate.relation,
        "ambiguous": False,
        "flavor": candidate.flavor,
        "difficulty": difficulty,
        "ambiguous_user_question": query,   # key kept for tasks-builder compatibility
        "clarification_question": "",        # empty -> C* criteria auto-NA downstream
        "branches": [
            {
                "reply": "",
                "ambiguous": False,
                "final_answer": answer,
                "prior_turns": list(prior_turns),
            }
        ],
        "gold": gold,
        "meta": {
            "subject": candidate.subject,
            "target": candidate.target,
            "competing_subjects": candidate.competing_subjects,
            "prior_turns_k": prior_turns_k,
            "prior_turns_count": len(prior_turns) // 2,
            "context_edges": edge_records,
        },
    }
