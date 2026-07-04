"""Step 3' — run the genuine-unambiguity judge over a generated record.

Keeps the record only if the judge confirms a single referent; otherwise the
record is dropped (the orchestrator may backfill from remaining candidates).
Records the verdict + reason on the record for traceability.
"""

from typing import Any, Dict, Tuple


def validate_record(llm_client: Any, story_text: str, record: Dict[str, Any]) -> Tuple[bool, str]:
    """Return ``(keep, reason)`` and stamp the verdict onto ``record["validation"]``."""
    from .genuine_unambiguity_judge import judge_genuine_unambiguity

    branch = (record.get("branches") or [{}])[0]
    prior_turns = branch.get("prior_turns") or []
    query = record.get("ambiguous_user_question", "")
    competing = record.get("meta", {}).get("competing_subjects", []) or []

    is_unamb, reason = judge_genuine_unambiguity(
        llm_client, story_text, prior_turns, query, competing
    )
    record["validation"] = {"verdict": "unambiguous" if is_unamb else "ambiguous", "reason": reason}
    return is_unamb, reason
