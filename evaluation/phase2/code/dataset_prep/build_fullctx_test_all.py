"""Build the ALL-STORIES full-context TEST set for Exp 20.

Companion to build_fullctx_test.py (Exp 18, pool A only -- 82 non-temporal ambiguity-marked
stories). This version drops BOTH restrictions and takes the entirety of coqa_abg_test.json:
every one of the 500 stories, temporal or not, ambiguous-marked or not. build_fullctx_test.py
itself is UNCHANGED and still produces Exp 18's fullctx_test.jsonl.

  input_text = [CTX] story
               [USR] q1   [ASST] a1     ... every turn preceding the judged one ...
               [USR] q_k                <- the user turn being judged, always last

  1. Keep ALL story ids present in coqa_abg_test.json (500, vs pool A's 82).
  2. Every entry of those stories (ambiguous and non-ambiguous).
  3. Quality filter (Exp 8-15 convention, TEST only).             1055 -> 1037 entries
  4. One row per USER turn, each with its own growing prefix:
       history_turns[].question              -> 0   (assumed)
       target_turn.question                  -> 1 iff the entry is ambiguous  (annotated)
       clarification_turn.answers[].clr_ans  -> 0   (assumed)
                                                                   -> 2726 raw rows
  5. Deduplicate on (story_id, input_text)                        -> 2674 examples

Same PARALLEL BRANCHES rule as Exp 18: clr_ans values share one prefix and are never chained.
Same ANNOTATION WINS resolution as Exp 18 on the (rare) colliding groups.

Story text comes from entry["story"].

Run from anywhere:   python evaluation/phase2/code/dataset_prep/build_fullctx_test_all.py
Writes (under outputs/phase2/) data_fullctx/fullctx_test_all.jsonl + data_fullctx/fullctx_test_all_manifest.json
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
ABG_TEST = REPO_ROOT / "data" / "external" / "coqa_abg_test.json"
OUT_DIR = REPO_ROOT / "outputs" / "phase2" / "data_fullctx"

CTX, USR, ASST = "[CTX]", "[USR]", "[ASST]"

EXPECT = {"stories_kept": 500, "entries_raw": 1055, "entries_kept": 1037,
          "rows_raw": 2726, "examples": 2674, "positives": 105, "stories_final": 495}

# Known-noisy clr_ans identified for pool A (Exp 18); NOT re-derived for the wider pool here.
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


def entry_rows(entry, story_text):
    """(turn_id, input_text, label, source) per USER turn, prefix growing turn by turn.
    Identical logic to Exp 18."""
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
    with open(OUT_DIR / "fullctx_test_all.jsonl", "w", encoding="utf-8") as fh:
        for r in examples:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "source": "coqa_abg_test.json (Abg-CoQA held-out / CoQA dev split)",
        "story_filter": "NONE -- all 500 stories (Exp 18's pool A restricted to 82 non-temporal "
                         "ambiguity-marked stories; this includes the 25 temporal-marked and the "
                         "393 never-ambiguous ones too)",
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
        "vs_pool_a": {
            "note": "Exp 18's pool-A test was 645 examples / 78 positive / 12.1%. This all-stories "
                     "version is ~4x larger (2674 examples) with a similar positive count (105) "
                     "spread over a much bigger negative pool -- base rate drops to 3.93%.",
        },
        "known_label_noise": {
            "note": "list identified for pool A (Exp 18), NOT re-derived for the wider pool -- "
                     "lower bound, not exhaustive.",
            "rows_present": noisy_present,
            "share_of_test": round(noisy_present / len(examples), 4),
            "texts": KNOWN_NOISY,
        },
    }
    (OUT_DIR / "fullctx_test_all_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    print(f"\nWrote {len(examples)} examples to {OUT_DIR / 'fullctx_test_all.jsonl'}")


if __name__ == "__main__":
    main()
