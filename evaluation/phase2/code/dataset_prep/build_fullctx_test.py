"""Build the fixed FULL-CONTEXT test set (pool A) for the matched real-vs-synthetic experiment.

Full-context companion to build_qonly_test.py. Same 82 stories, same quality filter, same
occurrences -- the ONLY difference is serialization and how rows are deduplicated.

  input_text = [CTX] story
               [USR] q1   [ASST] a1     ... every turn preceding the judged one ...
               [USR] q_k                <- the user turn being judged, always last

  1. Keep the 82 stories marked ' : no' (non-temporal) in story_ids_test_ambiguous.txt.
  2. Every entry of those stories from coqa_abg_test.json (ambiguous and non-ambiguous).
  3. Quality filter (Exp 8-15 convention, TEST only).            217 -> 203 entries
  4. One row per USER turn, each with its own growing prefix:
       history_turns[].question              -> 0   (assumed)
       target_turn.question                  -> 1 iff the entry is ambiguous  (annotated)
       clarification_turn.answers[].clr_ans  -> 0   (assumed)
                                                                  -> 658 raw rows
  5. Deduplicate on (story_id, input_text)                        -> 645 examples

PARALLEL BRANCHES. The clr_ans values of one clarification_turn are alternative replies at the
same juncture, not a sequence. They all share the prefix
    ... [USR] target question [ASST] clarification question
and are NEVER chained one after another. #examples from branches == #clr_ans.

NO MAX. Question-only had to collapse on (story, question text), which flattened 136 rows and
forced 30 contradictory labels into one. Full context keeps the history in the input, so those
rows stay distinct and both annotations survive -- positives go 75 -> 78.

Only 13 rows collide here, and where they do the rule is ANNOTATION WINS, not max: a row whose
source is "target" carries a real Abg-CoQA label; "history" and "clr_ans" rows are labelled 0 by
our assumption. An annotation always beats an assumption. Asserted: no group ever holds two
annotations that disagree (impossible under full context -- different history lengths give
different inputs).

Story text comes from entry["story"] -- none of these 82 stories exist in outputs/stories/.

Run from anywhere:   python evaluation/phase2/code/dataset_prep/build_fullctx_test.py
Writes (under outputs/phase2/) data_fullctx/fullctx_test.jsonl + data_fullctx/fullctx_test_manifest.json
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
OUT_DIR = REPO_ROOT / "outputs" / "phase2" / "data_fullctx"

CTX, USR, ASST = "[CTX]", "[USR]", "[ASST]"

EXPECT = {"stories_kept": 82, "entries_raw": 217, "entries_kept": 203,
          "rows_raw": 658, "examples": 645, "positives": 78, "stories_final": 78}

# Question-shaped clr_ans that are underspecified standalone. Recorded in the manifest ONLY --
# never used to drop a row (identifying them needs the ambiguity judgement under test).
KNOWN_NOISY = [
    "Yes, where?", "Yes, does he?", "Yes, was he?", "Yes, what was his name?",
    "Yes, where is it located?", "Which insect?",
    "No, I mean what countries border it?",
]


def norm(text):
    return " ".join(str(text).split())


def non_temporal_ids():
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


def entry_rows(entry, story_text):
    """(turn_id, input_text, label, source) per USER turn, prefix growing turn by turn."""
    rows = []
    ctx = [f"{CTX} {story_text}"]
    for h in sorted(entry.get("history_turns", []), key=lambda t: t.get("turn_id", 0)):
        q = norm(h.get("question", ""))
        rows.append((h.get("turn_id"), "\n".join(ctx + [f"{USR} {q}"]), 0, "history"))
        ctx.append(f"{USR} {q}")
        ctx.append(f"{ASST} {norm(h.get('answer', ''))}")

    target = entry["target_turn"]
    tid, tq = target.get("turn_id"), norm(target.get("question", ""))
    rows.append((tid, "\n".join(ctx + [f"{USR} {tq}"]),
                 1 if entry["ambiguity"] == "ambiguous" else 0, "target"))

    # Parallel branches: every clr_ans replies to the SAME clarification, so they share one
    # prefix and are never chained. Each contributes exactly one example.
    clar = entry.get("clarification_turn") or {}
    cq = norm(clar.get("question", ""))
    shared = ctx + [f"{USR} {tq}"] + ([f"{ASST} {cq}"] if cq else [])
    for a in clar.get("answers", []):
        reply = norm(a.get("clr_ans", ""))
        if reply:
            rows.append((tid, "\n".join(shared + [f"{USR} {reply}"]), 0, "clr_ans"))
    return rows


def resolve(group):
    """An annotation beats an assumption. Returns (label, origin)."""
    annotated = [(lab, src) for _, lab, src in group if src == "target"]
    if annotated:
        labels = {lab for lab, _ in annotated}
        assert len(labels) == 1, f"two annotations disagree on one input: {labels}"
        return labels.pop(), "annotated"
    return 0, "assumed"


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

    groups = defaultdict(list)     # (story_id, input_text) -> [(turn_id, label, source)]
    n_rows = Counter()
    for e in kept:
        sid = e["id"].split("|")[0]
        for turn_id, text, label, source in entry_rows(e, norm(e["story"])):
            groups[(sid, text)].append((turn_id, label, source))
            n_rows[source] += 1

    examples = []
    origins = Counter()
    for (sid, text), group in sorted(groups.items()):
        label, origin = resolve(group)
        origins[origin] += 1
        # report the role that set the label; ties go to the annotated one
        source = "target" if origin == "annotated" else group[0][2]
        examples.append({
            "story_id": sid,
            "turn_id": min(t for t, _, _ in group),
            "source": source,
            "label_origin": origin,
            "label": label,
            "input_text": text,
        })
    examples.sort(key=lambda r: (r["story_id"], r["turn_id"], r["input_text"]))

    n_pos = sum(r["label"] for r in examples)
    n_stories = len({r["story_id"] for r in examples})
    collisions = sum(1 for g in groups.values() if len(g) > 1)
    conflicts = sum(1 for g in groups.values() if len({lab for _, lab, _ in g}) > 1)

    # --- guards ---
    for r in examples:
        assert r["input_text"].startswith(CTX + " ")
        assert f"\n{USR} " in r["input_text"]
        assert r["input_text"].rsplit("\n", 1)[-1].startswith(USR + " "), "judged turn must be last"
        assert r["label"] in (0, 1)
        assert r["story_id"] in keep
    got = {"stories_kept": len(keep), "entries_raw": len(entries), "entries_kept": len(kept),
           "rows_raw": sum(n_rows.values()), "examples": len(examples), "positives": n_pos,
           "stories_final": n_stories}
    for k, want in EXPECT.items():
        assert got[k] == want, f"{k}: got {got[k]}, plan says {want}"

    noisy = set(KNOWN_NOISY)
    noisy_present = sum(1 for r in examples
                        if r["input_text"].rsplit(USR + " ", 1)[-1] in noisy)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "fullctx_test.jsonl", "w", encoding="utf-8") as fh:
        for r in examples:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "source": "coqa_abg_test.json (Abg-CoQA held-out / CoQA dev split)",
        "story_filter": "story_ids_test_ambiguous.txt, kept ' : no' (non-temporal) = pool A",
        "quality_filter": "TEST only: drop ambiguous entry if <2 branches or any Unknown org_ans/clr_ans",
        "serialization": "[CTX] story, then every preceding turn, judged USER turn last",
        "label_rule": "history -> 0 (assumed), target -> entry ambiguity (annotated), "
                       "clr_ans -> 0 (assumed). Dedup on (story_id, input_text); ANNOTATION WINS.",
        "branches": "clr_ans values are PARALLEL replies sharing one prefix, never chained",
        "clarification_turn_2": "EXCLUDED -- alternative wording of the same clarification",
        **got,
        "negatives": len(examples) - n_pos,
        "positive_rate": round(n_pos / len(examples), 4),
        "dropped_by_reason": dict(dropped),
        "raw_rows_by_source": dict(n_rows),
        "examples_by_label_origin": dict(origins),
        "rows_collapsed": sum(n_rows.values()) - len(examples),
        "colliding_groups": collisions,
        "groups_resolved_by_annotation": conflicts,
        "vs_question_only": {
            "raw_rows": "identical (658) -- same occurrences, both serializations",
            "qonly_examples": 522, "qonly_positives": 75,
            "note": "question-only collapses on (story, question text), losing 136 rows and "
                     "flattening 30 contradictory labels; full context keeps the history so only "
                     "13 collide and both annotations of a turn survive (75 -> 78 positives)",
        },
        "known_label_noise": {
            "note": "underspecified standalone clr_ans, arguably mislabelled 0. DOCUMENTED, NOT DROPPED.",
            "rows_present": noisy_present,
            "share_of_test": round(noisy_present / len(examples), 4),
            "texts": KNOWN_NOISY,
        },
    }
    (OUT_DIR / "fullctx_test_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    print(f"\nWrote {len(examples)} examples to {OUT_DIR / 'fullctx_test.jsonl'}")


if __name__ == "__main__":
    main()
