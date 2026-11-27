"""
Multi-turn clarification-dialogue generation from ambiguity trees (Step 2).

Backend-agnostic: the LLM client is Gemini (falling back to GROQ) if either key
is set, otherwise OpenRouter, so this module is not tied to any single provider.

Uses 4 prompt templates (initial question, clarification question,
user reply, final answer) and DFS traversal of the ambiguity tree to
generate complete conversational disambiguation datasets.
"""

import json
import random
import re
from copy import deepcopy
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from ...config import DEFAULT_GEMINI_FLASH_MODEL
from ...shared.env_utils_v2 import (
    resolve_gemini_api_key,
    resolve_openrouter_api_keys,
    resolve_openrouter_model_candidates,
)
from ...shared.gemini_client import (
    build_gemini_groq_fallback_client,
    configure_gemini_model,
    gemini_llm_call,
    GeminiGroqFallbackClient,
    _TextResponse,
)
from ...shared.openrouter_client import OpenRouterLLMClient


DialogueTurn = Dict[str, str]
DialogueRecord = Dict[str, Any]
Graph = Dict[str, List[List[str]]]
AmbiguityTree = Dict[str, Any]
QuestionBank = Dict[str, Dict[str, Any]]


DATASET: List[DialogueRecord] = []

# Punctuation→space table for fuzzy branch-key ↔ user-reply matching in the
# ordered-tree builder. The user-reply prompt forbids trailing punctuation, so a
# branch key such as "MCA Inc." must match a reply "It was MCA Inc" — raw
# substring matching fails on the period and silently drops the branch's text.
_MATCH_PUNCT_TABLE = str.maketrans(
    {c: " " for c in r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""}
)


def build_llm_client(
    gemini_api_key: Optional[str] = None,
    gemini_model_name: str = DEFAULT_GEMINI_FLASH_MODEL,
    groq_api_keys: Optional[List[str]] = None,
    groq_models: Optional[List[str]] = None,
    openrouter_api_keys: Optional[List[str]] = None,
    openrouter_models: Optional[List[str]] = None,
    verbose: bool = True,
) -> Any:
    """Build the LLM client: Gemini (falling back to GROQ), otherwise OpenRouter.

    Returns a GeminiGroqFallbackClient if Gemini/GROQ are available, otherwise
    falls back to a pure OpenRouterLLMClient wrapped in a thin shim so callers
    can always use the same ``generate_text`` / ``generate_content`` interface.
    """
    # Try Gemini + GROQ first (existing path)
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

    # Pure OpenRouter path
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
    """Wraps OpenRouterLLMClient to expose the same interface as GeminiGroqFallbackClient."""

    def __init__(self, client: OpenRouterLLMClient) -> None:
        self._client = client

    def generate_text(self, prompt: str, label: str = "", verbose: Optional[bool] = None) -> str:
        if label and (verbose is None or verbose):
            print(f"  [LLM] {label} [OpenRouter]", flush=True)
        return self._client.call(prompt)

    def generate_content(self, prompt: str) -> Any:
        return _TextResponse(self.generate_text(prompt, verbose=False))


class DialogueGenerator:
    INITIAL_QUESTION_TEMPLATE = """
You are a dataset generation system.
Your task is to generate ONLY a single user question.
The question must be ambiguous. Given the story, it should not be a question with a single clear answer from the text.

Context (story):
{story}

Target relation:
{rel}

Task:
Generate the FIRST question a user would ask about the concept that "{rel}" represents after reading the story.
Do NOT use the raw relation name "{rel}" in the question — instead, understand what it means and phrase the question naturally.

Strict requirements:
- The output MUST be a QUESTION.
- The output MUST contain EXACTLY ONE question mark (?).
- The question mark MUST be the FINAL character of the output.
- The output MUST NOT contain quotation marks (' or ").
- The output MUST NOT contain extra symbols, punctuation, or commentary.
- The question MUST be ambiguous and vague — it should NOT have a single clear answer.
- The question MUST NOT refer to any specific object, entity, instance, number, or occurrence.
- The question MUST be short and direct — one sentence, no hedging phrases like "I want to make sure" or "I was wondering".
- Do NOT start the question with "I" — phrase it as a direct question.
- Do NOT mention the story.
- Do NOT add explanations.
- Do NOT ask multiple questions.
- Take the context of the story into account to make the question feel grounded but still ambiguous.

Output rules:
- Output ONLY the question text.
- Exactly ONE sentence.
- English only.
"""

    # Answer-aware variant of the initial-question prompt. The plain
    # INITIAL_QUESTION_TEMPLATE only sees the relation name, so it invents a
    # unifying theme blind to what each branch actually resolves to — producing
    # questions that name entities absent from the story ("that building"),
    # describe only one branch, or whose answer is unrelated to the branches.
    # This variant is given every branch as "subject -> answer" so the question
    # is constrained to be one that EACH branch genuinely answers, grounded only
    # in story entities. It also makes two ambiguity judgments: (a) whether the
    # branches are genuinely distinguishable (different real answers) — when they
    # all collapse to one answer there is nothing to be ambiguous about; and
    # (b) whether the OPENING QUESTION AS PHRASED is referentially ambiguous given
    # the story, i.e. a reader honestly couldn't tell which candidate is meant.
    # Judgment (b) catches the "Who's he?" / "What kind of country is it?" failures
    # where a pronoun/demonstrative is captured by one salient story entity even
    # though the branch answers differ. A false (b) triggers one re-craft attempt
    # (see _RECRAFT_RULES); if that also fails the relation is dropped.
    INITIAL_QUESTION_AWARE_TEMPLATE = """
You are a dataset generation system. Output ONLY one JSON object.

Context (story):
{story}
{prior_section}
The user is about to ask one opening question. Depending on which entity they
mean, the question resolves to a different answer. Here is each candidate
(its subject and the answer that branch resolves to) for the relation "{rel}":
{branches}

Task:
Write the SINGLE opening question the user most naturally asks, such that:
- It is SPOKEN BY THE USER, in the first person, as their own naturally
  under-specified request for information. It is the question that TRIGGERS a
  clarification, NOT a question that asks the user to clarify.
  * CORRECT (user asking): "What genre is the movie?" / "How much did it earn?" /
    "When did one of the other films open?"
  * WRONG (assistant addressing the user): "Which movie's genre are you asking
    about?" / "Could you clarify what you mean?" / "Do you mean X or Y?"
  Therefore the question MUST NOT contain "you", "your", "are you asking",
  "could you", "do you mean", "would you like", or any phrasing that addresses
  the listener — the user is the speaker, not the addressee.
- It must NOT reference the source text itself: no "the story", "the article",
  "the piece", "mentioned", "according to". A real person asking would not say
  these.
- EACH candidate above is a valid answer to it (the question fits every branch,
  it does not describe only one of them).
- It is GROUNDED in the story: do NOT invent any object, place, person, or thing
  that is not actually in the story. If no entity of a needed type exists in the
  story, do not pretend one does.
- It stays ambiguous about WHICH candidate is meant: do NOT name a specific
  subject or reveal a specific answer.
{prior_rules}- It reads as one short, natural question. Do NOT use the raw relation name
  "{rel}". Do NOT start with "I".

Also make TWO separate judgments about the question you wrote:

1. "answers_differ": Are the candidates' answers genuinely DIFFERENT from each
   other? If every candidate resolves to essentially the SAME answer, set this
   false (there is nothing to be ambiguous about). ALSO set this false when the
   candidates are just the SAME relation over the SAME pair of entities with the
   direction/roles merely SWAPPED — e.g. "Ormsgill spoke to Nares" vs "Nares spoke
   to Ormsgill", or "X married Y" vs "Y married X". That is one fact viewed from
   either end, not two competing answers, and the opening question cannot encode
   which direction is meant — so it is NOT genuinely ambiguous.

2. "opening_referentially_ambiguous": Read ONLY your opening question against the
   story, with NO knowledge of the candidate list. Could a careful reader of the
   story honestly NOT tell which of the candidate subjects is meant — i.e. do at
   least TWO candidates remain live readings of the question? Set this FALSE if:
   - The question uses a pronoun or demonstrative ("he", "she", "it", "that",
     "that one", "the country", "the man") whose most natural antecedent in the
     story is ONE specific, salient entity — so a reader would simply resolve it
     to that entity and never think to ask which candidate is meant. (e.g. "Who's
     he?" right after the story makes one man most salient; "What kind of country
     is it?" when one country dominates the story.)
   - The story context makes one candidate the obvious intended referent, so the
     question is not really open between the candidates.
   - One of the "candidates" is not a real reading of the question at all (e.g. a
     reflexive/degenerate option like the place-name itself answering "where is
     it"), leaving effectively one genuine reading.
   Set it TRUE only if the question genuinely leaves two or more candidates open.

Return ONLY this JSON (no code fences, no commentary):
{{
  "question": "<the opening question, ending with exactly one '?', no quotes inside>",
  "answers_differ": true or false,
  "opening_referentially_ambiguous": true or false,
  "reason": "<one short sentence>"
}}
"""

    CLARIFICATION_QUESTION_TEMPLATE = """
You are a dataset generation system.
Your task is to generate ONLY a clarification question.

Context (story):
{story}

Original ambiguous user question:
"{initial_question}"

Target relation under clarification:
{rel}

Available options (one per line — these are the option NAMES the user must choose
between; the parenthetical fact is background for YOUR understanding only and MUST
NOT appear in the question):
{options}

Task:
Generate ONE short, natural clarification question that asks the user to pick
between the available options BY NAME ONLY. The assistant is responding directly
to the user's question above — keep it brief and on-point. The ONLY purpose of
this turn is to ask which option the user meant; it must NOT begin to answer the
question.

Strict requirements:
- The clarification question MUST list every option's "<option name>" verbatim,
  and NOTHING about each option except its name.
- Do NOT append any descriptor, role, relative clause, or fact to any option
  (no "X, who is …", no "X that did …", no "X speaking to …"). Just the bare name.
- Do NOT reveal, hint at, or restate any option's resolved answer — the
  parenthetical facts above are for your understanding and are FORBIDDEN in the
  output. If you find yourself adding "who", "which", "that", or any clause after
  an option name, delete it.
- The clarification question MUST ask the user to choose exactly ONE option.
- Do NOT introduce new entities or concepts not already in the option names.
- Do NOT repeat the original question verbatim.
- Do NOT add preamble phrases like "Just to clarify", "To make sure I understand", or "I want to confirm".
- Start directly with the question — e.g. "Do you mean X or Y?" or "Are you asking about X, Y, or Z?".
- One sentence only, no hedging.

Output rules:
- Output ONLY the clarification question.
- One sentence only.
- English only.
"""

    USER_REPLY_TEMPLATE = """
You are a dataset generation system.
Your task is to generate ONLY a short user reply.

Context (story):
{story}

Relation being clarified:
{rel}

Chosen option:
{option}

Task:
Generate a short, natural user reply that selects the chosen option.

Strict requirements:
- The reply MUST contain the chosen option "{option}" verbatim.
- The reply MUST NOT mention any other options.
- The reply MUST NOT add extra information or explanation.
- The reply MUST NOT contain quotation marks.
- Do NOT start with "I" — use a direct, natural phrasing like "It was {option}" or "{option}, definitely".
- One short phrase or sentence only.

Output rules:
- Output ONLY the reply text.
- One short phrase or sentence.
- NO punctuation at the end.
- English only.
"""

    FINAL_ANSWER_TEMPLATE = """
You are a dataset generation system.
Your task is to generate ONLY the final answer.

Context (story):
{story}

Target relation:
{rel}

Resolved answer values (ALL must be used):
{values}

Task:
Generate the final answer strictly using the resolved values above in a short, natural, human-like way.

Strict requirements:
- EVERY value listed MUST appear in the output.
- NO value may be omitted.
- If there are MORE THAN ONE VALUES, write all of them joined by ',' or conjuctions like 'and', 'or'.
- If there is ONE value, output a sentence is complete and has no other extra information except for the value.
- If there are MULTIPLE values, mention ALL values in one sentence.
- Do NOT add explanations, background, or any extra information. It should have the information of the relation and the value, NOTHIN ELSE.
- Do NOT introduce new values.
- Do NOT restate the question.
- Do NOT use quotation marks.
- The output MUST NOT end with any punctuation.
- Make the final answer as human-like as possible.

Output rules:
- Output ONLY the final answer in a natural, human-like way.
- Just complete the sentence using ONLY the final answer values and the relation {rel} in natural languge WITHOUT ADDING ANYTHING ELSE.
- You can use dummy pronouns or passive sentence if you find answering directly requires more information.
- Exactly ONE sentence.
- NO punctuation at the end.
- English only.
"""

    def __init__(
        self,
        story_text: str,
        gemini_api_key: Optional[str] = None,
        model_name: str = DEFAULT_GEMINI_FLASH_MODEL,
        groq_api_keys: Optional[List[str]] = None,
        groq_model_candidates: Optional[List[str]] = None,
        openrouter_api_keys: Optional[List[str]] = None,
        openrouter_model_candidates: Optional[List[str]] = None,
        dotenv_path: Optional[str] = None,
        verbose: bool = False,
        llm_client: Optional[Any] = None,
    ) -> None:
        self.story_text = story_text
        self.model_name = model_name
        self.verbose = verbose
        self.llm_call_count = 0

        if llm_client is not None:
            self.model = llm_client
        else:
            resolved_gemini_key: Optional[str] = None
            try:
                resolved_gemini_key = resolve_gemini_api_key(gemini_api_key, dotenv_path=dotenv_path)
            except ValueError:
                resolved_gemini_key = (gemini_api_key or "").strip() or None

            self.model = build_llm_client(
                gemini_api_key=resolved_gemini_key,
                gemini_model_name=model_name,
                groq_api_keys=groq_api_keys,
                groq_models=groq_model_candidates,
                openrouter_api_keys=openrouter_api_keys,
                openrouter_models=openrouter_model_candidates,
                verbose=verbose,
            )

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message, flush=True)

    def generate_question_from_template(
        self,
        template_string: str,
        input_dict: Dict[str, Any],
        label: str = "LLM call",
    ) -> str:
        self.llm_call_count += 1
        formatted_prompt = template_string.format(**input_dict)
        return gemini_llm_call(
            self.model,
            formatted_prompt,
            label=f"[{self.llm_call_count}] {label}",
            verbose=self.verbose,
        )

    def llm_initial_question(self, relation: str) -> str:
        return self.generate_question_from_template(
            self.INITIAL_QUESTION_TEMPLATE,
            {"story": self.story_text, "rel": relation},
            label=f"Initial question for relation '{relation}'",
        )

    def _branch_answer_summary(self, node: Dict[str, Any]) -> List[Tuple[str, List[str]]]:
        """For an ambiguous node, return ``(subject, [resolved answers])`` per branch.

        The subject is the branch key (after Step 1's relabel this is the entity
        that owns the answer); the answers are the target-relation objects the
        branch resolves to (via :meth:`_resolved_objects`). Used to make the
        initial question answer-aware so it can't drift away from what the
        branches actually answer.
        """
        summary: List[Tuple[str, List[str]]] = []
        for option_key, child in (node.get("user") or {}).items():
            summary.append((str(option_key), self._resolved_objects(child)))
        return summary

    # Phrasings that betray the opener is an ASSISTANT turn (addressing the user)
    # rather than the USER's own under-specified question, or that reference the
    # source text. The opening turn must be spoken by the user and read as a real
    # person's request, so any of these → reject and fall back. Matched
    # case-insensitively with word boundaries on a lowercased copy.
    _OPENER_FORBIDDEN_PATTERNS = (
        r"\byou\b", r"\byour\b", r"\byou're\b",          # addresses the listener
        r"\bare you asking\b", r"\bdo you mean\b",        # explicit clarify-the-user phrasing
        r"\bcould you\b", r"\bwould you\b", r"\bcan you\b",
        r"\bwould you like\b",
        r"\bthe story\b", r"\bthe article\b", r"\bthe piece\b",  # references the source text
        r"\baccording to\b", r"\bmentioned\b",
    )

    @classmethod
    def _validate_initial_question(cls, text: Any) -> Optional[str]:
        """Accept the model's question only if it meets the downstream contract:
        a single non-empty line ending in exactly one '?', no quotes, AND it reads
        as the user's own under-specified question — not an assistant turn that
        asks the user to clarify, and not a turn that references the source text.
        Returns the cleaned question, or ``None`` if it should be rejected (caller
        falls back to the relation-only generator).
        """
        if not isinstance(text, str):
            return None
        q = " ".join(text.strip().split())
        if not q or q.count("?") != 1 or not q.endswith("?"):
            return None
        if '"' in q or "'" in q:
            return None
        lowered = q.lower()
        if any(re.search(pat, lowered) for pat in cls._OPENER_FORBIDDEN_PATTERNS):
            return None
        return q

    @staticmethod
    def _format_prior_turns_block(prior_turns: Optional[List[Dict[str, str]]]) -> str:
        """Render prior Q/A turns as ``User: ... / Assistant: ...`` lines (or "")."""
        lines: List[str] = []
        for turn in prior_turns or []:
            if not isinstance(turn, dict):
                continue
            speaker = str(turn.get("speaker", "")).strip().lower()
            role = "User" if speaker == "user" else "Assistant"
            text = str(turn.get("text", "")).strip()
            if text:
                lines.append(f"{role}: {text}")
        return "\n".join(lines)

    # Stronger anti-capture instruction injected on a re-craft attempt, after the
    # first opening question was judged referentially un-ambiguous (a pronoun /
    # demonstrative captured by one salient story entity, or the story otherwise
    # singling out one candidate). It tells the model exactly how the previous
    # attempt failed and forces the referring expression to range over the set.
    _RECRAFT_RULES = (
        '- RE-CRAFT: your previous opening question "{prev_q}" was NOT genuinely '
        'ambiguous — a reader resolved it to ONE candidate ({prev_reason}). '
        'Rewrite it so it CANNOT be pinned to a single candidate: do NOT open '
        'with a bare pronoun or demonstrative ("he", "she", "it", "that", '
        '"that one", "the country") whose antecedent in the story is one salient '
        'entity. Scope the referring expression across the WHOLE candidate set '
        '(e.g. "one of those two people", "one of the regions", "either of them") '
        'and ask about the shared relation, so at least two candidates stay live '
        'readings. Do NOT use the words "you", "your", "the story", or "mentioned".\n'
    )

    def llm_initial_question_aware(
        self,
        relation: str,
        node: Dict[str, Any],
        prior_turns: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[str, bool, str]:
        """Generate an answer-aware initial question for an ambiguous root node.

        When ``prior_turns`` are supplied (K≥1), the question is generated
        *prior-turn-aware*: the model is shown the turns that will precede the
        opening question and instructed not to let any referring expression bind
        to an entity named in them (which would silently resolve the ambiguity by
        coreference — the "distractor capture" failure). Without that guard a bare
        demonstrative like "that film" attaches to the prior-turn topic instead of
        ranging over the competing subjects.

        Two judgments are returned from the same call: whether the branches resolve
        to genuinely different answers (``answers_differ``) and whether the *opening
        question as phrased* is referentially ambiguous between the candidates given
        the story (``opening_referentially_ambiguous``). The latter catches the
        "Who's he?" / "What kind of country is it?" failures where a pronoun is
        captured by one salient story entity even though the branch answers differ.
        On a referential-capture verdict we make ONE re-craft attempt with a
        stronger anti-capture instruction (per the "re-craft, don't just drop"
        policy); if it still fails, ``genuinely_ambiguous`` comes back ``False`` and
        the caller drops the relation.

        Returns ``(question, genuinely_ambiguous, reason)``. Falls back to the
        relation-only :meth:`llm_initial_question` (and ``genuinely_ambiguous=True``)
        on any parse/validation failure, so a flaky JSON response never blocks
        dialogue generation.
        """
        branches = self._branch_answer_summary(node)
        if len(branches) < 2:
            # Not a real fork — nothing to be answer-aware about.
            return self.llm_initial_question(relation), True, ""

        rel_readable = ("entity" if relation == "@@start" else relation).replace("_", " ").lower()
        branch_lines = "\n".join(
            f'- subject "{subject}" -> answer: {", ".join(answers) if answers else "(unresolved)"}'
            for subject, answers in branches
        )

        prior_block = self._format_prior_turns_block(prior_turns)
        if prior_block:
            prior_section = (
                "\nPrior conversation turns (these come immediately BEFORE the "
                "opening question the user is about to ask):\n" + prior_block + "\n"
            )
            prior_rules = (
                '- CRITICAL: the opening question comes RIGHT AFTER the prior turns '
                'above, which discuss one or more specific named entities. Your '
                'question MUST NOT be readable as being about any entity named in '
                'those prior turns. Do NOT use a bare demonstrative or pronoun '
                '("that film", "this book", "it", "that one") whose nearest '
                'antecedent would be an entity from the prior turns — that silently '
                'resolves the reference by coreference and destroys the ambiguity. '
                'Instead scope the reference across the whole candidate set (e.g. '
                '"one of the other books", "another of those films"), so '
                'it stays ambiguous about which candidate is meant.\n'
            )
        else:
            prior_section = ""
            prior_rules = ""

        # First attempt, then up to one re-craft if the opener is referentially
        # captured by a single story entity (pronoun/demonstrative or story
        # context singling one candidate out).
        extra_rules = ""
        last_question: Optional[str] = None
        last_reason = ""
        for attempt in range(2):
            self.llm_call_count += 1
            prompt = self.INITIAL_QUESTION_AWARE_TEMPLATE.format(
                story=self.story_text, rel=rel_readable, branches=branch_lines,
                prior_section=prior_section, prior_rules=prior_rules + extra_rules,
            )
            label = (
                f"[{self.llm_call_count}] Answer-aware initial question for "
                f"'{relation}'" + (" (re-craft)" if attempt else "")
            )
            raw = gemini_llm_call(
                self.model, prompt, label=label, verbose=self.verbose,
            )
            parsed = self._parse_json_object(raw)
            question = (
                self._validate_initial_question(parsed.get("question"))
                if isinstance(parsed, dict) else None
            )
            if question is None:
                # Unparseable / contract-violating response.
                if last_question is not None:
                    # Keep the prior valid attempt rather than discarding it.
                    return last_question, False, last_reason or "referentially un-ambiguous opener"
                self._log(
                    f"[QuestionBank] answer-aware generation for '{relation}' did not "
                    f"parse — falling back to relation-only question"
                )
                return self.llm_initial_question(relation), True, ""

            answers_differ = parsed.get("answers_differ")
            opener_ambig = parsed.get("opening_referentially_ambiguous")
            reason = str(parsed.get("reason", "") or "")

            # answers_differ collapsing → no real ambiguity, no re-craft can help.
            if answers_differ is False:
                return question, False, reason or "all branches resolve to the same answer"

            # Opener is genuinely ambiguous → accept. Default to ambiguous unless
            # the model explicitly flags referential capture.
            if opener_ambig is not False:
                return question, True, reason

            # Referentially captured. Re-craft once; if this was already the
            # re-craft, give up and signal drop.
            last_question, last_reason = question, reason
            if attempt == 0:
                extra_rules = self._RECRAFT_RULES.format(
                    prev_q=question, prev_reason=reason or "one salient entity",
                )
                self._log(
                    f"[QuestionBank] '{relation}' opener not referentially ambiguous "
                    f"({reason}) — re-crafting once"
                )
                continue

        # Re-craft also failed: caller drops the relation.
        self._log(
            f"[QuestionBank] '{relation}' opener still not referentially ambiguous "
            f"after re-craft ({last_reason}) — flagging for drop"
        )
        return last_question or self.llm_initial_question(relation), False, last_reason

    @staticmethod
    def _parse_json_object(text: str) -> Optional[dict]:
        """Extract a JSON object from an LLM response (fenced block first, then the
        first ``{...}`` span). Returns ``None`` if nothing parses."""
        try:
            fenced = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.IGNORECASE | re.DOTALL)
            blocks = fenced.findall(text or "")
            if blocks:
                return json.loads(blocks[0])
            start = (text or "").find("{")
            end = (text or "").rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(text[start:end + 1])
        except (json.JSONDecodeError, ValueError, TypeError):
            return None
        return None

    @staticmethod
    def _resolved_objects(node: Dict[str, Any]) -> List[str]:
        """Collect the resolved answer values (target-relation objects) under a branch.

        Walks to the leaves and returns the first element of each ``FinalAnswer``
        entry — the object of the target-relation fact that this branch resolves to.
        Used to gloss each clarification option with its underlying fact so the LLM
        can phrase the relation's direction correctly.
        """
        objects: List[str] = []
        seen: set = set()

        def _walk(current: Any) -> None:
            if not isinstance(current, dict):
                return
            if current.get("ambiguous") is False:
                for entry in current.get("FinalAnswer") or []:
                    if isinstance(entry, list) and entry:
                        value = entry[0]
                        if value not in seen:
                            seen.add(value)
                            objects.append(value)
            else:
                for child in (current.get("user") or {}).values():
                    _walk(child)

        _walk(node)
        return objects

    def _format_option_facts(
        self,
        options: List[str],
        target_relation: str,
        option_facts: Optional[List[str]],
    ) -> str:
        """Render the options block, annotating each option with its underlying fact."""
        rel_readable = target_relation.replace("_", " ").lower()
        lines: List[str] = []
        for index, option in enumerate(options):
            fact = None
            if option_facts is not None and index < len(option_facts):
                fact = option_facts[index]
            if fact:
                lines.append(f'- "{option}"  (fact: {option} {rel_readable} {fact})')
            else:
                lines.append(f'- "{option}"')
        return "\n".join(lines)

    def llm_clarification_question(
        self,
        relation: str,
        options: List[str],
        initial_question: str,
        option_facts: Optional[List[str]] = None,
        answer_relation: Optional[str] = None,
    ) -> str:
        # ``relation`` is the edge-relation label used as the question-bank key; the
        # direction gloss should read in terms of the *answer* (target) relation,
        # which is what each option's FinalAnswer is about.
        rel_for_facts = answer_relation or relation
        options_str = self._format_option_facts(options, rel_for_facts, option_facts)
        return self.generate_question_from_template(
            self.CLARIFICATION_QUESTION_TEMPLATE,
            {
                "story": self.story_text,
                "rel": rel_for_facts,
                "options": options_str,
                "initial_question": initial_question,
            },
            label=f"Clarification question for relation '{relation}'",
        )

    def build_question_bank_llm(
        self,
        relations: Iterable[str],
        story_relations: Optional[Dict[str, Any]] = None,
        prior_turns_by_relation: Optional[Dict[str, Dict[str, List[Dict[str, str]]]]] = None,
    ) -> QuestionBank:
        """Build the per-relation question bank.

        When ``story_relations`` (the top-level ``{relation: root_node}`` map) is
        provided, the initial question for each ambiguous top-level relation is
        generated *answer-aware* — constrained to a question every branch can
        answer and grounded in the story — instead of from the relation name
        alone. Relations whose branches all collapse to the same answer (no real
        ambiguity) are recorded in ``self.flagged_unambiguous_relations`` so the
        caller can drop them. Inner-edge relations (not top-level) keep the
        relation-only generation; their initial question is never used as a
        dialogue's opening turn.

        ``prior_turns_by_relation`` (``{relation: {branch_source: turns}}``, from
        Step 2a) makes the answer-aware question *prior-turn-aware*: the branch-
        independent prior block for a relation is passed in so the opening question
        is built to stay ambiguous given those turns (no demonstrative captured by
        a prior-turn entity).
        """
        question_bank: QuestionBank = {}
        relation_list = list(relations)
        story_relations = story_relations or {}
        prior_turns_by_relation = prior_turns_by_relation or {}
        self.flagged_unambiguous_relations = set()
        self._log(f"Building question bank for {len(relation_list)} relations")

        for index, relation in enumerate(relation_list, start=1):
            self._log(f"[QuestionBank] ({index}/{len(relation_list)}) relation '{relation}'")
            root_node = story_relations.get(relation)
            if isinstance(root_node, dict) and root_node.get("ambiguous") is True:
                # Prior turns are branch-independent — grab the one shared block.
                branch_map = prior_turns_by_relation.get(relation) or {}
                prior_block = next((t for t in branch_map.values() if t), None)
                initial_question, genuinely_ambiguous, reason = self.llm_initial_question_aware(
                    relation, root_node, prior_turns=prior_block,
                )
                if not genuinely_ambiguous:
                    self.flagged_unambiguous_relations.add(relation)
                    self._log(
                        f"[QuestionBank] '{relation}' flagged NOT genuinely ambiguous "
                        f"(branches resolve to the same answer, or the opening "
                        f"question is referentially captured by one entity) — {reason}"
                    )
            else:
                initial_question = self.llm_initial_question(relation)
            initial_questions = [initial_question]

            def make_clarification_fn(rel: str, initial_q: str) -> Callable[..., str]:
                def clarification_fn(
                    options: List[str],
                    option_facts: Optional[List[str]] = None,
                    answer_relation: Optional[str] = None,
                ) -> str:
                    relation_key = "entity" if rel == "@@start" else rel
                    return self.llm_clarification_question(
                        relation_key,
                        options,
                        initial_q,
                        option_facts=option_facts,
                        answer_relation=answer_relation,
                    )
                return clarification_fn

            question_bank[relation] = {
                "initial_questions": initial_questions,
                "clarification_fn": make_clarification_fn(relation, initial_question),
            }

        return question_bank

    def make_user_reply(self, option: str, relation: str) -> str:
        return self.generate_question_from_template(
            self.USER_REPLY_TEMPLATE,
            {"story": self.story_text, "rel": relation, "option": option},
            label=f"User reply for option '{option}' ({relation})",
        )

    def make_final_answer(self, final_answers: List[List[str]], target_relation: str) -> str:
        values = [value for value, _ in final_answers]
        values_str = ", ".join(values)
        return self.generate_question_from_template(
            self.FINAL_ANSWER_TEMPLATE,
            {"story": self.story_text, "rel": target_relation, "values": values_str},
            label=f"Final answer for relation '{target_relation}'",
        )

    @staticmethod
    def start_clarification_question(
        relation: str,
        options: List[str],
        question_bank: QuestionBank,
        option_facts: Optional[List[str]] = None,
        answer_relation: Optional[str] = None,
    ) -> str:
        return question_bank[relation]["clarification_fn"](
            options, option_facts, answer_relation,
        )

    def dfs_generate_dialogues(
        self,
        node: Dict[str, Any],
        story_id: str,
        target_relation: str,
        dialogue_so_far: List[DialogueTurn],
        question_bank: QuestionBank,
    ) -> List[DialogueRecord]:
        results: List[DialogueRecord] = []

        if node.get("ambiguous") is False:
            answer_text = self.make_final_answer(node["FinalAnswer"], target_relation)
            full_dialogue = dialogue_so_far + [{"speaker": "assistant", "text": answer_text}]
            results.append({
                "story_id": story_id,
                "target_relation": target_relation,
                "dialogue": full_dialogue,
            })
            return results

        clarification_options = node["clarificationOptions"]
        options = [option for option, _ in clarification_options]
        relation = clarification_options[0][1]

        # Gloss each option with the underlying fact (entity + target relation +
        # resolved object) so the clarification prompt can phrase the relation's
        # direction correctly instead of just listing entity names.
        option_facts = [
            ", ".join(self._resolved_objects(node["user"].get(option, {}))) or ""
            for option in options
        ]

        if relation == "@@start":
            clarification_question = self.start_clarification_question(
                target_relation, options, question_bank,
                option_facts=option_facts, answer_relation=target_relation,
            )
        else:
            clarification_fn = question_bank[relation]["clarification_fn"]
            clarification_question = clarification_fn(
                options, option_facts, target_relation,
            )

        dialogue_with_clarification = dialogue_so_far + [
            {"speaker": "assistant", "text": clarification_question}
        ]

        for option in options:
            # @@start is an internal sentinel meaning the split happens at the root
            # of the relation tree; pass the actual relation name so the LLM has
            # meaningful context for the user-reply prompt.
            reply_relation = target_relation if relation == "@@start" else relation
            user_reply = self.make_user_reply(option, reply_relation)
            child_node = node["user"][option]
            results.extend(
                self.dfs_generate_dialogues(
                    child_node,
                    story_id,
                    target_relation,
                    dialogue_with_clarification + [{"speaker": "user", "text": user_reply}],
                    question_bank,
                )
            )

        return results

    def generate_dialogues_for_relation(
        self,
        story_id: str,
        target_relation: str,
        root_node: Dict[str, Any],
        question_bank: QuestionBank,
    ) -> List[DialogueRecord]:
        self._log(f"Generating dialogues for story '{story_id}', relation '{target_relation}'")
        initial_question = random.choice(question_bank[target_relation]["initial_questions"])
        base_dialogue = [{"speaker": "user", "text": initial_question}]
        dialogues = self.dfs_generate_dialogues(
            root_node, story_id, target_relation, base_dialogue, question_bank,
        )
        self._log(f"Completed relation '{target_relation}' with {len(dialogues)} dialogue branches")
        return dialogues

    def generate_full_dataset(
        self,
        ambiguity_tree: Dict[str, Dict[str, Any]],
        question_bank: QuestionBank,
    ) -> List[DialogueRecord]:
        all_dialogues: List[DialogueRecord] = []
        for story_id, relations in ambiguity_tree.items():
            for target_relation, root_node in relations.items():
                dialogs = self.generate_dialogues_for_relation(
                    story_id, target_relation, root_node, question_bank,
                )
                all_dialogues.extend(dialogs)
        return all_dialogues

    @staticmethod
    def show_conversation(example: DialogueRecord) -> None:
        print(f"Story ID        : {example['story_id']}")
        print(f"Target relation : {example['target_relation']}")
        print("=" * 60)
        for turn in example["dialogue"]:
            speaker = "\U0001f464 User" if turn["speaker"] == "user" else "\U0001f916 Assistant"
            print(f"{speaker}: {turn['text']}")
        print("=" * 60)

    @classmethod
    def show_story_conversations(cls, dataset: List[DialogueRecord], story_id: str) -> None:
        examples = [entry for entry in dataset if entry["story_id"] == story_id]
        print(f"Total conversations for story {story_id}: {len(examples)}\n")
        for index, example in enumerate(examples, start=1):
            print(f"\nConversation {index}")
            cls.show_conversation(example)

    @staticmethod
    def generate_ordered_tree(
        clean_tree: Dict[str, Dict[str, Any]],
        dialogues: List[DialogueRecord],
    ) -> Dict[str, Any]:
        def sanitize_structure(node: Any) -> None:
            if isinstance(node, dict):
                if "currentPath" in node:
                    del node["currentPath"]
                if "clarificationOptions" in node:
                    node["clarification_options"] = node["clarificationOptions"]
                    del node["clarificationOptions"]
                for value in node.values():
                    sanitize_structure(value)
            elif isinstance(node, list):
                for item in node:
                    sanitize_structure(item)

        def _norm_for_match(text: str) -> str:
            # Lowercase, drop punctuation, collapse whitespace. The user-reply
            # prompt forbids end punctuation ("NO punctuation at the end"), so a
            # branch key like "MCA Inc." would never match a reply "It was MCA
            # Inc" under a raw substring test — leaving the tree node without
            # user_reply / final_answer_text. Normalizing both sides fixes that.
            if not isinstance(text, str):
                return ""
            return " ".join(text.lower().translate(_MATCH_PUNCT_TABLE).split())

        def get_all_matching_dialogues(
            dialogue_list: List[DialogueRecord],
            choice_sequence: List[str],
        ) -> List[DialogueRecord]:
            matches: List[DialogueRecord] = []
            for dialogue in dialogue_list:
                match = True
                for index, choice_key in enumerate(choice_sequence):
                    user_turn_index = 2 + (index * 2)
                    if user_turn_index >= len(dialogue["dialogue"]):
                        match = False
                        break
                    reply_text = dialogue["dialogue"][user_turn_index]["text"]
                    if _norm_for_match(choice_key) not in _norm_for_match(reply_text):
                        match = False
                        break
                if match:
                    matches.append(dialogue)
            return matches

        def enrich_node(
            node: Dict[str, Any],
            current_dialogues: List[DialogueRecord],
            choice_history: List[str],
            turn_index: int,
        ) -> None:
            if turn_index == 1 and current_dialogues:
                node["initial_question"] = current_dialogues[0]["dialogue"][0]["text"]
                node["clarification_question"] = current_dialogues[0]["dialogue"][1]["text"]

            if "user" in node:
                for option_key, child_node in node["user"].items():
                    new_history = choice_history + [option_key]
                    matching_dialogues = get_all_matching_dialogues(current_dialogues, new_history)
                    matching_dialogue = matching_dialogues[0] if matching_dialogues else None

                    if matching_dialogue:
                        child_node["user_reply"] = matching_dialogue["dialogue"][turn_index + 1]["text"]
                        if child_node.get("ambiguous"):
                            child_node["clarification_question"] = matching_dialogue["dialogue"][turn_index + 2]["text"]
                            enrich_node(child_node, matching_dialogues, new_history, turn_index + 2)
                        else:
                            child_node["final_answer_text"] = matching_dialogue["dialogue"][turn_index + 2]["text"]

        def reorder_node(node: Dict[str, Any]) -> Dict[str, Any]:
            ordered_node: Dict[str, Any] = {}
            if "user_reply" in node:
                ordered_node["user_reply"] = node["user_reply"]
            if "ambiguous" in node:
                ordered_node["ambiguous"] = node["ambiguous"]
            if "initial_question" in node:
                ordered_node["initial_question"] = node["initial_question"]
            if "clarification_options" in node:
                ordered_node["clarification_options"] = node["clarification_options"]
            if "clarification_question" in node:
                ordered_node["clarification_question"] = node["clarification_question"]
            if "user" in node:
                ordered_node["user"] = {}
                for key, value in node["user"].items():
                    ordered_node["user"][key] = reorder_node(value)
            if "final_answer_text" in node:
                ordered_node["final_answer_text"] = node["final_answer_text"]
            if "FinalAnswer" in node:
                ordered_node["FinalAnswer"] = node["FinalAnswer"]
            return ordered_node

        final_tree: Dict[str, Any] = {}
        for story_id, relations in clean_tree.items():
            final_tree[story_id] = {}
            for relation_name, relation_data in relations.items():
                current_node = deepcopy(relation_data)
                sanitize_structure(current_node)
                relevant_dialogues = [
                    dialogue
                    for dialogue in dialogues
                    if dialogue["story_id"] == story_id and dialogue["target_relation"] == relation_name
                ]
                if relevant_dialogues:
                    enrich_node(current_node, relevant_dialogues, [], 1)
                final_tree[story_id][relation_name] = reorder_node(current_node)

        return final_tree


def extract_relations(graph: Graph) -> List[str]:
    relations = set()
    for _, edges in graph.items():
        for _, relation in edges:
            relations.add(relation)
    return sorted(relations)


def normalize_story_graph(graph_data: Dict[str, Any], story_id: str) -> Graph:
    if story_id in graph_data and isinstance(graph_data[story_id], dict):
        return graph_data[story_id]
    return graph_data


def normalize_story_ambiguity_tree(
    ambiguity_data: Dict[str, Any],
    story_id: str,
) -> Dict[str, Dict[str, Any]]:
    if story_id in ambiguity_data and isinstance(ambiguity_data[story_id], dict):
        return {story_id: ambiguity_data[story_id]}
    return {story_id: ambiguity_data}


def _collect_referenced_relations(
    story_relations: Dict[str, Any],
) -> List[str]:
    """Return every relation referenced anywhere in an ambiguity tree.

    Includes (a) the top-level target-relation keys, and (b) every inner edge
    relation appearing in ``clarificationOptions[*][1]`` at any depth. The DFS
    dialogue generator looks up inner-edge relations in the question bank, so
    they must all be present even if they aren't top-level ambiguous relations.

    Preserves insertion order so logs read top-level-first.
    """
    seen: Dict[str, None] = {}

    def _walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        for opt in node.get("clarificationOptions") or []:
            if isinstance(opt, list) and len(opt) >= 2 and isinstance(opt[1], str):
                rel = opt[1]
                if rel and rel != "@@start" and rel not in seen:
                    seen[rel] = None
        for child in (node.get("user") or {}).values():
            _walk(child)

    for rel_name, root_node in story_relations.items():
        if rel_name not in seen:
            seen[rel_name] = None
        _walk(root_node)

    return list(seen.keys())


def save_dialogues_jsonl(dialogues: List[DialogueRecord], output_path: str) -> None:
    with open(output_path, "w", encoding="utf-8") as file_obj:
        for dialogue in dialogues:
            file_obj.write(json.dumps(dialogue, ensure_ascii=False) + "\n")


def save_dialogues_json(dialogues: List[DialogueRecord], output_path: str) -> None:
    with open(output_path, "w", encoding="utf-8") as file_obj:
        json.dump(dialogues, file_obj, indent=4, ensure_ascii=False)


def save_ordered_tree_json(ordered_tree: Dict[str, Any], output_path: str) -> None:
    with open(output_path, "w", encoding="utf-8") as file_obj:
        json.dump(ordered_tree, file_obj, indent=4, ensure_ascii=False)


def run_story_pipeline(
    story_id: str,
    ambiguity_tree: Dict[str, Any],
    graph: Dict[str, Any],
    story_text: str,
    gemini_api_key: Optional[str] = None,
    model_name: str = DEFAULT_GEMINI_FLASH_MODEL,
    groq_api_keys: Optional[List[str]] = None,
    groq_model_candidates: Optional[List[str]] = None,
    openrouter_api_keys: Optional[List[str]] = None,
    openrouter_model_candidates: Optional[List[str]] = None,
    random_seed: Optional[int] = None,
    dotenv_path: Optional[str] = None,
    verbose: bool = True,
    llm_client: Optional[Any] = None,
    prior_turns_by_relation: Optional[Dict[str, Dict[str, List[Dict[str, str]]]]] = None,
) -> Dict[str, Any]:
    def log(message: str) -> None:
        if verbose:
            print(message, flush=True)

    if random_seed is not None:
        random.seed(random_seed)
        log(f"Random seed set to {random_seed}")

    log(f"Preparing pipeline for story '{story_id}'")
    story_graph = normalize_story_graph(graph, story_id)
    story_ambiguity_tree = normalize_story_ambiguity_tree(ambiguity_tree, story_id)
    # Restrict the question bank to relations actually referenced by the
    # (already ambiguous-only-filtered) tree — at any depth. We need the
    # top-level target relations AND every inner-edge relation appearing in
    # nested clarificationOptions, because the DFS dialogue generator looks
    # those up too (see build_question_bank_llm / dfs_generate_dialogues).
    relations = _collect_referenced_relations(story_ambiguity_tree.get(story_id, {}))
    log(f"Building question bank for {len(relations)} referenced relation(s)")

    helper = DialogueGenerator(
        story_text=story_text,
        gemini_api_key=gemini_api_key,
        model_name=model_name,
        groq_api_keys=groq_api_keys,
        groq_model_candidates=groq_model_candidates,
        openrouter_api_keys=openrouter_api_keys,
        openrouter_model_candidates=openrouter_model_candidates,
        dotenv_path=dotenv_path,
        verbose=verbose,
        llm_client=llm_client,
    )
    log("Starting question bank generation")
    story_relations = story_ambiguity_tree.get(story_id, {})
    question_bank = helper.build_question_bank_llm(
        relations,
        story_relations=story_relations,
        prior_turns_by_relation=prior_turns_by_relation,
    )

    # Drop relations the answer-aware pass judged not genuinely ambiguous (every
    # branch resolves to the same answer) before generating any dialogue, so they
    # never reach the dataset/tree/viz. Edits the per-story map in place.
    flagged = getattr(helper, "flagged_unambiguous_relations", set())
    flagged_present = [rel for rel in flagged if rel in story_relations]
    for rel in flagged_present:
        del story_relations[rel]
    if flagged_present:
        log(
            f"Dropping {len(flagged_present)} not-genuinely-ambiguous relation(s) "
            f"(same answer across all branches): {flagged_present}"
        )

    log("Question bank ready; generating dialogues")
    all_dialogues = helper.generate_full_dataset(story_ambiguity_tree, question_bank)
    log(f"Generated {len(all_dialogues)} dialogues; building ordered tree")
    ordered_tree = helper.generate_ordered_tree(story_ambiguity_tree, all_dialogues)
    log("Ordered tree generation complete")

    return {
        "story_id": story_id,
        "relations": relations,
        "dialogues": all_dialogues,
        "ordered_tree": ordered_tree,
        "flagged_unambiguous": sorted(flagged_present),
    }
