"""Build the ALL-STORIES question-only TEST set for Exp 19.

Companion to build_qonly_test.py (Exp 17, pool A only -- 82 non-temporal ambiguity-marked
stories). This version drops BOTH restrictions and takes the entirety of coqa_abg_test.json:
every one of the 500 stories, temporal or not, ambiguous-marked or not. build_qonly_test.py
itself is UNCHANGED and still produces Exp 17's qonly_test.jsonl.

Spec: MATCHED_EVAL_SETUP.md, Step 2 -- same recipe, wider story pool.

  1. Keep ALL story ids present in coqa_abg_test.json (500, vs pool A's 82).
  2. Take EVERY entry of those stories (ambiguous and non-ambiguous).
  3. Quality filter (Exp 8-15 convention, TEST only): drop an 'ambiguous' entry with <2
     clarification branches or any 'Unknown' org_ans/clr_ans.       1055 -> 1037 entries
  4. Expand each entry to one row per USER turn:
       history_turns[].question              -> 0
       target_turn.question                  -> 1 iff the entry is ambiguous
       clarification_turn.answers[].clr_ans  -> 0   (the user's reply to the clarification)
                                                                     -> 2726 raw rows
     clarification_turn_2 is EXCLUDED, same reason as Exp 17: alternative wording of the same
     clarification, not a second hop.
  5. Collapse MAX on (story_id, question_text).                     -> 2095 examples

No curation of clr_ans -- same policy as Exp 17. KNOWN_NOISY below is the list identified for
pool A; it has NOT been re-derived for the ~300 additional entries this wider pool adds, so
treat the "known_label_noise" manifest field as a lower bound, not exhaustive.

Story text comes from entry["story"] -- not outputs/stories/ (different CoQA split).

Run from anywhere:   python evaluation/phase2/code/dataset_prep/build_qonly_test_all.py
Writes (under outputs/phase2/) data_qonly/qonly_test_all.jsonl + data_qonly/qonly_test_all_manifest.json
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
ABG_TEST = REPO_ROOT / "data" / "external" / "coqa_abg_test.json"
OUT_DIR = REPO_ROOT / "outputs" / "phase2" / "data_qonly"

CTX, USR = "[CTX]", "[USR]"

# Expected shapes -- asserted so a silent data change is caught here.
EXPECT = {"stories_kept": 500, "entries_raw": 1055, "entries_kept": 1037,
          "rows_raw": 2726, "examples": 2095, "positives": 100, "stories_final": 495}

# Known-noisy clr_ans identified for pool A (Exp 17); NOT re-derived for the wider pool here.
KNOWN_NOISY = [
    "Yes, where?", "Yes, does he?", "Yes, was he?", "Yes, what was his name?",
    "Yes, where is it located?", "Which insect?",
    "No, I mean what countries border it?",
]


def norm(text):
    return " ".join(str(text).split())


def all_story_ids():
    """Every story id present in coqa_abg_test.json -- no temporality or ambiguity filter."""
    return {e["id"].split("|")[0] for e in json.loads(ABG_TEST.read_text(encoding="utf-8"))["data"]}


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
    """One (turn_id, text, label, source) per USER turn of this entry. Identical to Exp 17."""
    rows = []
    for h in sorted(entry.get("history_turns", []), key=lambda t: t.get("turn_id", 0)):
        rows.append((h.get("turn_id"), norm(h.get("question", "")), 0, "history"))
    target = entry["target_turn"]
    tid = target.get("turn_id")
    rows.append((tid, norm(target.get("question", "")),
                 1 if entry["ambiguity"] == "ambiguous" else 0, "target"))
    for a in (entry.get("clarification_turn") or {}).get("answers", []):
        text = norm(a.get("clr_ans", ""))
        if text:
            rows.append((tid, text, 0, "clr_ans"))
    return rows


def main():
    keep = all_story_ids()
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
        turn_id = min(t for t, lab, _ in seen if lab == label)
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
    with open(OUT_DIR / "qonly_test_all.jsonl", "w", encoding="utf-8") as fh:
        for r in examples:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "source": "coqa_abg_test.json (Abg-CoQA held-out / CoQA dev split)",
        "story_filter": "NONE -- all 500 stories (Exp 17's pool A restricted to 82 non-temporal "
                         "ambiguity-marked stories; this includes the 25 temporal-marked and the "
                         "393 never-ambiguous ones too)",
        "quality_filter": "TEST only: drop ambiguous entry if <2 branches or any Unknown org_ans/clr_ans",
        "label_rule": "MAX on (story_id, question_text); 1 if the question is ever an ambiguous target",
        "story_text_from": "entry['story']",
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
            "note": "list identified for pool A (Exp 17), NOT re-derived for the wider pool -- "
                     "lower bound, not exhaustive.",
            "rows_present": noisy_present,
            "share_of_test": round(noisy_present / len(examples), 4),
            "texts": KNOWN_NOISY,
        },
    }
    (OUT_DIR / "qonly_test_all_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    print(f"\nWrote {len(examples)} examples to {OUT_DIR / 'qonly_test_all.jsonl'}")


if __name__ == "__main__":
    main()
