#!/usr/bin/env python3
"""Assemble the judge's verdicts on the 100-sample balanced set and score them
against gold — the A1 confusion matrices (detailed + 2-class), stratified by
flavor/difficulty, plus A2/B1 agreement on the unambiguous half.

Judge (Claude Opus 4.8) verdicts:
  * ambiguous half (50): REUSED verbatim from results/llm_judge/judge-labels.json (already judged
    with the same 3-pass protocol in the original LLM-as-Judge run).
  * unambiguous half (50): judged here, BLIND (from _blinded_unamb.txt, gold hidden).
    All 50 -> a1=unambiguous, b1=correct; a2=yes for the 25 anaphoric (priors-pinned)
    queries listed below, else no.

Vague is folded into "ambiguous" for the 2-class matrix (both mean "not directly
answerable / not unambiguous").

Run from anywhere (paths are relative to this file):
  python evaluation/phase1/code/balanced_recheck/build_balanced_judge.py
"""

import json
import os
from collections import Counter

PHASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TASKS = os.path.join(PHASE, "data", "balanced_recheck", "tasks_balanced.json")
AMBIG_JUDGE = os.path.join(PHASE, "results", "llm_judge", "judge-labels.json")
OUT_JUDGE = os.path.join(PHASE, "results", "balanced_recheck", "judge-labels-balanced.json")

# The 25 unambiguous queries whose referent is fixed by the PRIOR TURNS (anaphoric
# / definite) -> a2=yes. All other unambiguous queries name the subject -> a2=no.
A2_YES = {
    "32at8r96gl9dmhyu5trno3z8vz1sub__BAKES__u1",
    "336kav9kyqs1yr11lf9606shu6yy2o__ACCEPTED__u1",
    "34pgfrqonobxfi49dzxaeqtilddjwy__ATTRIBUTED_CAUSE__u1",
    "37kgen7nj3q3hka6wqozjs7y13vpp0__CONTRASTS_WITH__u1",
    "384pi804xs1x6vme7md3zwb1grc0su__EXHIBITED__u1",
    "39owyr0epkrlzldd9aodkpm63cryf0__BLEW_ACROSS__u1",
    "39rp059mehtvsncjl5e6748eftabm8__DESIGNATED_AS__u1",
    "39u1bhvtdlru2nyqf90cbz5uli13t0__HOSTED_AT__u1",
    "3a7y0r2p2ooc4i9zn4twg97pu6hjx7__CONSIDERED_STUPID__u1",
    "3atpcq38j8aq3uw5yu2l6obf6v5yac__ADDRESSED__u1",
    "3atthhxxwaog97pt5m8w48sphziix0__ABBREVIATED_AS__u1",
    "3azhrg4cu4ktme1zh7c2ro3poai308__ACCUSED_OF__u1",
    "3g2ul9a02de618o1l8v9d6pw52s76t__GATHERED_AT__u1",
    "3gnczx450inwug447762txi32nyapk__LOCATED_IN__u1",
    "3hwrjooet52wxl18ftcikld5ao4sei__BELONGED_TO__u1",
    "3j4q2z4uty3e158m8phjbr54z6owqh__CLASSIFIED_AS__u1",
    "3jpsl1dz5szwrvsrrstap8d824han0__ANTICIPATED__u1",
    "3lrliptpeq9vjp7ouf1uxgw48azakk__CATEGORIZED_AS__u1",
    "3n2bf7y2vqu5j0f5lxo2tfbc92imht__DATES_BACK_TO__u1",
    "3strjbfxowr0yl6x0fsbslmwwwctka__CLASSIFIED_AS__u1",
    "3ts1ar6uqqe2k1hcm1yd7c29yzm7fj__AVOIDED__u1",
    "3v5q80fxixr0io4dwuggacw4kvo32n__CALLED_TO__u1",
    "3velcll3gkjo9f2axlh462bwwp9f16__ACTED_AS_REGENT_FOR__u1",
    "3w2lolrxlbfni6t5wqngs6le8llkre__HAS_OFFICE_AT__u1",
    "3yhh42uu5bfa2irondg2nax6ot4l0t__ASSASSINATED_IN__u1",
}


def choice(fn, val):
    return {"from_name": fn, "to_name": "query", "type": "choices", "value": {"choices": [val]}}


def flatten_judge(path):
    """sample_id -> {a1,a2,b1} from a Label-Studio judge file."""
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for it in d:
        sid = it.get("data", {}).get("sample_id")
        if not sid:
            continue
        rec = {}
        for r in it.get("annotations", [{}])[0].get("result", []):
            fn = r.get("from_name")
            if fn in ("a1", "a2", "b1"):
                ch = r.get("value", {}).get("choices", [])
                rec[fn] = ch[0] if ch else ""
        out[sid] = rec
    return out


def main():
    tasks = json.load(open(TASKS, encoding="utf-8"))
    gold = {t["data"]["sample_id"]: t for t in tasks}
    ambig_judge = flatten_judge(AMBIG_JUDGE)

    # Combined judge verdicts per sample_id.
    judge = {}
    out_items = []
    for t in tasks:
        sid = t["data"]["sample_id"]
        if t["source"] == "ambiguous":
            j = ambig_judge.get(sid, {})
            a1, a2, b1 = j.get("a1", ""), j.get("a2", ""), j.get("b1", "")
        else:  # unambiguous — judged here
            a1, b1 = "unambiguous", "correct"
            a2 = "yes" if sid in A2_YES else "no"
        judge[sid] = {"a1": a1, "a2": a2, "b1": b1}
        out_items.append({
            "data": {"sample_id": sid},
            "annotations": [{"result": [choice("a1", a1), choice("a2", a2), choice("b1", b1)]}],
        })
    json.dump(out_items, open(OUT_JUDGE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ── A1 confusion (detailed): rows=gold, cols=judge ────────────────────────
    def fold(v):
        return "unambiguous" if v == "unambiguous" else "not-unambiguous"

    detailed = Counter()
    twoclass = Counter()
    for sid, t in gold.items():
        g = t["gold"]["a1"]                    # "ambiguous" | "unambiguous"
        jv = judge[sid]["a1"]                  # unambiguous | ambiguous | vague
        detailed[(g, jv)] += 1
        twoclass[(g, fold(jv))] += 1

    def show_detailed():
        cols = ["unambiguous", "ambiguous", "vague"]
        lines = ["gold \\ judge      " + "  ".join(f"{c:>11}" for c in cols)]
        for g in ["unambiguous", "ambiguous"]:
            row = "  ".join(f"{detailed.get((g,c),0):>11}" for c in cols)
            lines.append(f"gold={g:12} {row}")
        return "\n".join(lines)

    def show_twoclass():
        cols = ["unambiguous", "not-unambiguous"]
        lines = ["gold \\ judge      " + "  ".join(f"{c:>15}" for c in cols)]
        for g in ["unambiguous", "ambiguous"]:
            row = "  ".join(f"{twoclass.get((g,c),0):>15}" for c in cols)
            lines.append(f"gold={g:12} {row}")
        return "\n".join(lines)

    # ── stratified A1 recall on the unambiguous half ──────────────────────────
    strat = Counter(); strat_correct = Counter()
    for sid, t in gold.items():
        if t["source"] != "unambiguous":
            continue
        cell = (t["flavor"], t["difficulty"])
        strat[cell] += 1
        if judge[sid]["a1"] == "unambiguous":
            strat_correct[cell] += 1

    # ── A2 / B1 agreement on unambiguous half ─────────────────────────────────
    a2_agree = b1_agree = n_un = 0
    for sid, t in gold.items():
        if t["source"] != "unambiguous":
            continue
        n_un += 1
        if judge[sid]["a2"] == t["gold"].get("a2"):
            a2_agree += 1
        if judge[sid]["b1"] == t["gold"].get("b1"):
            b1_agree += 1

    print("=== A1 confusion — DETAILED (rows=gold, cols=judge) ===")
    print(show_detailed())
    print("\n=== A1 confusion — 2-CLASS (vague folded into not-unambiguous) ===")
    print(show_twoclass())
    tp = twoclass[("unambiguous", "unambiguous")]
    fn_ = twoclass[("unambiguous", "not-unambiguous")]
    fp = twoclass[("ambiguous", "unambiguous")]
    tn = twoclass[("ambiguous", "not-unambiguous")]
    print(f"\naccuracy={100*(tp+tn)/100:.0f}%  "
          f"| unambiguous: P={tp/(tp+fp):.2%} R={tp/(tp+fn_):.2%}  "
          f"| not-unambiguous: P={tn/(tn+fn_):.2%} R={tn/(tn+fp):.2%}")
    print("\n=== A1 recall on unambiguous half, by flavor/difficulty ===")
    for cell in sorted(strat):
        print(f"  {cell[0]:16}/{cell[1]:5}: {strat_correct[cell]}/{strat[cell]} "
              f"called unambiguous")
    print(f"\n=== A2/B1 agreement vs gold (unambiguous half, n={n_un}) ===")
    print(f"  a2: {a2_agree}/{n_un} ({100*a2_agree/n_un:.0f}%)  |  "
          f"b1: {b1_agree}/{n_un} ({100*b1_agree/n_un:.0f}%)")
    print(f"\nwrote {OUT_JUDGE}")


if __name__ == "__main__":
    main()
