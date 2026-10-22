"""Build the fixed question-only TEST set (pool A) for the matched real-vs-synthetic experiment.

Spec: MATCHED_EVAL_SETUP.md, Step 2.

  1. Keep the 82 stories marked ' : no' (non-temporal) in story_ids_test_ambiguous.txt.
  2. Take EVERY entry of those stories from coqa_abg_test.json (ambiguous and non-ambiguous).
  3. Quality filter (Exp 8-15 convention, TEST only): drop an 'ambiguous' entry with <2
     clarification branches or any 'Unknown' org_ans/clr_ans.        217 -> 203 entries
  4. Expand each entry to one row per USER turn:
       history_turns[].question              -> 0
       target_turn.question                  -> 1 iff the entry is ambiguous
       clarification_turn.answers[].clr_ans  -> 0   (the user's reply to the clarification)
                                                                     -> 658 raw rows
     clarification_turn_2 is EXCLUDED: it is an alternative wording of the same clarification,
     branching off the same target turn (sometimes word-for-word identical), not a second hop.
  5. Collapse MAX on (story_id, question_text): Abg-CoQA entries are history-length slices of
     ONE dialogue per story, so the same question recurs across entries, sometimes with
     opposite labels. One example per key, label = max.              -> 522 examples

No curation of clr_ans. Filtering them by "which look ambiguous" needs exactly the judgement the
classifier is under test for, so every clr_ans is labelled 0 and the residual noise (~7 rows,
1.3%, e.g. "Yes, where?") is documented in the manifest instead of dropped.

Story text comes from entry["story"] -- NOT outputs/stories/, where none of these 82 stories
exist (they are from a different CoQA split).

Run from anywhere:   python evaluation/phase2/code/dataset_prep/build_qonly_test.py
Writes (under outputs/phase2/) data_qonly/qonly_test.jsonl + data_qonly/qonly_test_manifest.json
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
INDEX = REPO_ROOT / "data" / "dataset-prep" / "non-temporal_curation" / "story_ids_test_ambiguous.txt"
ABG_TEST = REPO_ROOT / "data" / "external" / "coqa_abg_test.json"
OUT_DIR = REPO_ROOT / "outputs" / "phase2" / "data_qonly"

CTX, USR = "[CTX]", "[USR]"

# Expected shapes from the plan -- asserted so a silent data change is caught here.
EXPECT = {"stories_kept": 82, "entries_raw": 217, "entries_kept": 203,
          "rows_raw": 658, "examples": 522, "positives": 75, "stories_final": 78}

# Question-shaped clr_ans that are underspecified as standalone inputs, so label 0 is arguably
# wrong. Recorded for the manifest ONLY -- never used to drop a row (see module docstring).
KNOWN_NOISY = [
    "Yes, where?", "Yes, does he?", "Yes, was he?", "Yes, what was his name?",
    "Yes, where is it located?", "Which insect?",
    "No, I mean what countries border it?",
]


def norm(text):
    return " ".join(str(text).split())


def non_temporal_ids():
    """Story ids marked ' : no' in the human-verified index."""
    ids = set()
    for line in INDEX.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if ":" not in line:
            continue
        sid, verdict = line.split(":", 1)
        if verdict.strip().lower() == "no":
            ids.add(sid.strip())
    return ids


def degenerate(entry):
    """Exp 8-15 quality filter. Drop reason for an ambiguous entry, or None if clean."""
    answers = entry.get("clarification_turn", {}).get("answers", [])
    if len(answers) < 2:
        return "single_branch"
    for a in answers:
        for key in ("org_ans", "clr_ans"):
            if str(a.get(key, "")).strip().lower() == "unknown":
                return "unknown_answer"
    return None


def user_turn_rows(entry):
    """One (turn_id, text, label, source) per USER turn of this entry.

    turn_id is provenance only -- Max groups on (story_id, text), never on turn_id, so a
    clr_ans can never overwrite a history or target turn. A clr_ans reuses its parent
    target's turn_id rather than inventing an incremented one.
    """
    rows = []
    for h in sorted(entry.get("history_turns", []), key=lambda t: t.get("turn_id", 0)):
        rows.append((h.get("turn_id"), norm(h.get("question", "")), 0, "history"))
    target = entry["target_turn"]
    tid = target.get("turn_id")
    rows.append((tid, norm(target.get("question", "")),
                 1 if entry["ambiguity"] == "ambiguous" else 0, "target"))
    # the user's reply to the clarification question -- a genuine user turn, label 0
    for a in (entry.get("clarification_turn") or {}).get("answers", []):
        text = norm(a.get("clr_ans", ""))
        if text:
            rows.append((tid, text, 0, "clr_ans"))
    return rows


def main():
    keep = non_temporal_ids()
    entries = [e for e in json.loads(ABG_TEST.read_text(encoding="utf-8"))["data"]
               if e["id"].split("|")[0] in keep]

    kept, dropped = [], Counter()
    for e in entries:
        if not norm(e.get("target_turn", {}).get("question", "")):
            dropped["no_target_question"] += 1
            continue
        if e["ambiguity"] == "ambiguous":
            reason = degenerate(e)
            if reason:
                dropped[reason] += 1
                continue
        kept.append(e)

    # expand to user turns, then collapse MAX on (story_id, question_text)
    groups = defaultdict(list)   # (story_id, question) -> [(turn_id, label, source)]
    story_text = {}
    n_rows = Counter()
    for e in kept:
        sid = e["id"].split("|")[0]
        story_text[sid] = norm(e["story"])
        for turn_id, question, label, source in user_turn_rows(e):
            groups[(sid, question)].append((turn_id, label, source))
            n_rows[source] += 1

    examples = []
    for (sid, question), seen in sorted(groups.items()):
        label = max(lab for _, lab, _ in seen)
        # keep the lowest turn_id among the rows that set the winning label
        turn_id = min(t for t, lab, _ in seen if lab == label)
        # a key reached by more than one role is reported as the non-clr role
        sources = {src for _, _, src in seen}
        source = ("target" if "target" in sources
                  else "history" if "history" in sources else "clr_ans")
        examples.append({
            "story_id": sid,
            "turn_id": turn_id,
            "label": label,
            "source": source,
            "target_only_text": f"{CTX} {story_text[sid]}\n{USR} {question}",
        })
    examples.sort(key=lambda r: (r["story_id"], r["turn_id"], r["target_only_text"]))

    n_pos = sum(r["label"] for r in examples)
    n_stories = len({r["story_id"] for r in examples})
    conflicts = sum(1 for seen in groups.values() if len({lab for _, lab, _ in seen}) > 1)
    by_source = Counter(r["source"] for r in examples)
    # clr_ans texts that also occur as a history/target turn in the same story (expect 0)
    clr_overlap = sum(1 for seen in groups.values()
                      if "clr_ans" in {s for _, _, s in seen} and len({s for _, _, s in seen}) > 1)
    noisy = set(KNOWN_NOISY)
    noisy_present = sum(1 for r in examples
                        if r["target_only_text"].rsplit(USR + " ", 1)[-1] in noisy)

    # --- guards ---
    for r in examples:
        assert r["target_only_text"].startswith(CTX + " ")
        assert f"\n{USR} " in r["target_only_text"]
        assert r["label"] in (0, 1)
        assert r["story_id"] in keep
    assert clr_overlap == 0, f"a clr_ans text collides with a history/target turn ({clr_overlap})"
    got = {"stories_kept": len(keep), "entries_raw": len(entries), "entries_kept": len(kept),
           "rows_raw": sum(n_rows.values()), "examples": len(examples), "positives": n_pos,
           "stories_final": n_stories}
    for k, want in EXPECT.items():
        assert got[k] == want, f"{k}: got {got[k]}, plan says {want}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "qonly_test.jsonl", "w", encoding="utf-8") as fh:
        for r in examples:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "source": "coqa_abg_test.json (Abg-CoQA held-out / CoQA dev split)",
        "story_filter": "story_ids_test_ambiguous.txt, kept ' : no' (non-temporal) = pool A",
        "quality_filter": "TEST only: drop ambiguous entry if <2 branches or any Unknown org_ans/clr_ans",
        "label_rule": "MAX on (story_id, question_text); 1 if the question is ever an ambiguous target",
        "story_text_from": "entry['story'] (0 of these 82 stories exist in outputs/stories/)",
        **got,
        "negatives": len(examples) - n_pos,
        "positive_rate": round(n_pos / len(examples), 4),
        "dropped_by_reason": dict(dropped),
        "raw_rows_by_source": dict(n_rows),
        "examples_by_source": dict(by_source),
        "duplicate_rows_collapsed": sum(n_rows.values()) - len(examples),
        "label_conflicts_resolved_to_1": conflicts,
        "clr_ans_colliding_with_a_history_or_target_turn": clr_overlap,
        "clarification_turn_2": "EXCLUDED -- alternative wording of the same clarification, "
                                 "not a second hop",
        "known_label_noise": {
            "note": "underspecified standalone clr_ans, arguably mislabelled 0. DOCUMENTED, NOT DROPPED "
                     "-- filtering them would need the ambiguity judgement under test.",
            "rows_present": noisy_present,
            "share_of_test": round(noisy_present / len(examples), 4),
            "texts": KNOWN_NOISY,
        },
    }
    (OUT_DIR / "qonly_test_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    print(f"\nWrote {len(examples)} examples to {OUT_DIR / 'qonly_test.jsonl'}")


if __name__ == "__main__":
    main()
