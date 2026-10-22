#!/usr/bin/env python3
"""Shuffled, source-blind re-judge of A1 over all 100 samples.

The judge (Claude Opus 4.8) re-scored A1 for every sample from
`_shuffled_blind_view.txt` — 100 items in randomized order, opaque item IDs,
anonymized story labels, showing ONLY story + priors + query (the 3-pass Pass-1
view). The judge did NOT know each item's source (ambiguous vs unambiguous),
gold, flavor, or difficulty while judging; the mapping was sealed in
`_shuffled_mapping_DONOTOPEN.json` and only opened here, after judging.

This removes the batch-level bias of the first pass (where the judge knew the 50
were the constructed-unambiguous set). Residual limitation: 9 ambiguous samples
have no prior turns (only ambiguous samples can) — a minor structural tell on
those 9; and the judge has memory of the earlier passes. A1 is judged on
story+priors+query only, so the empty-clarification structural difference of the
unambiguous half is not visible.

Run from anywhere (paths are relative to this file):
  python evaluation/phase1/code/balanced_recheck/build_blind_recheck.py
"""

import json
import os
from collections import Counter

PHASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MAPPING = os.path.join(PHASE, "results", "balanced_recheck", "_shuffled_mapping_DONOTOPEN.json")

# Judge's blind A1 verdicts, by opaque item id. Default = unambiguous; the two
# sets below are the items judged not-unambiguous.
AMBIG = {
    "item_002", "item_004", "item_006", "item_007", "item_009", "item_011",
    "item_012", "item_014", "item_016", "item_018", "item_024", "item_025",
    "item_033", "item_034", "item_036", "item_038", "item_045", "item_048",
    "item_049", "item_050", "item_054", "item_056", "item_061", "item_063",
    "item_069", "item_071", "item_073", "item_074", "item_076", "item_078",
    "item_081", "item_082", "item_085", "item_086", "item_087", "item_088",
    "item_089", "item_091", "item_092", "item_094", "item_098", "item_099",
}
VAGUE = {"item_001", "item_084", "item_097"}


def judge_a1(item_id):
    if item_id in VAGUE:
        return "vague"
    if item_id in AMBIG:
        return "ambiguous"
    return "unambiguous"


def main():
    mapping = json.load(open(MAPPING, encoding="utf-8"))
    assert len(mapping) == 100

    fold = lambda v: "unambiguous" if v == "unambiguous" else "not-unambiguous"
    detailed = Counter()
    twoclass = Counter()
    by_source_correct = Counter()
    by_source_total = Counter()

    for iid, m in mapping.items():
        gold = m["gold_a1"]              # ambiguous | unambiguous
        jv = judge_a1(iid)
        detailed[(gold, jv)] += 1
        twoclass[(gold, fold(jv))] += 1
        by_source_total[m["source"]] += 1
        # "correct" = judge's 2-class matches gold's 2-class
        gold2 = "unambiguous" if gold == "unambiguous" else "not-unambiguous"
        if fold(jv) == gold2:
            by_source_correct[m["source"]] += 1

    print("=== BLIND re-judge: A1 confusion — DETAILED (rows=gold, cols=judge) ===")
    cols = ["unambiguous", "ambiguous", "vague"]
    print("gold \\ judge      " + "  ".join(f"{c:>11}" for c in cols))
    for g in ["unambiguous", "ambiguous"]:
        print(f"gold={g:12} " + "  ".join(f"{detailed.get((g,c),0):>11}" for c in cols))

    print("\n=== BLIND re-judge: A1 confusion — 2-CLASS (vague folded) ===")
    print("gold \\ judge         unambiguous  not-unambiguous")
    for g in ["unambiguous", "ambiguous"]:
        print(f"gold={g:12} {twoclass.get((g,'unambiguous'),0):>11}  "
              f"{twoclass.get((g,'not-unambiguous'),0):>15}")
    tp = twoclass[("unambiguous", "unambiguous")]
    fn_ = twoclass[("unambiguous", "not-unambiguous")]
    fp = twoclass[("ambiguous", "unambiguous")]
    tn = twoclass[("ambiguous", "not-unambiguous")]
    print(f"\naccuracy={100*(tp+tn)/100:.0f}%  "
          f"| unambiguous: P={tp/(tp+fp):.2%} R={tp/(tp+fn_):.2%}  "
          f"| not-unambiguous: P={tn/(tn+fn_):.2%} R={tn/(tn+fp):.2%}")

    print("\n=== agreement with the (non-blind) first pass ===")
    print("first pass 2-class:  unamb R=100% (50/50), 5 gold-ambiguous called unambiguous")
    print(f"blind pass 2-class:  unamb R={tp/(tp+fn_):.0%} ({tp}/{tp+fn_}), "
          f"{fp} gold-ambiguous called unambiguous")
    match = "IDENTICAL" if (tp == 50 and fp == 5) else "DIFFERENT"
    print(f"-> {match} confusion matrix (blind vs non-blind)")


if __name__ == "__main__":
    main()
