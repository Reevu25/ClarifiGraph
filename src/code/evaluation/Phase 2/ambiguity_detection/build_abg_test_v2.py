"""Build the NEW real test set from coqa_abg_test.json (Abg-CoQA held-out / CoQA dev split),
restricted to the manually-verified NON-TEMPORAL ambiguity stories.

Why v2 (vs build_abg_test.py): the old test sourced coqa_abg_train.json and picked stories
"disjoint from the 79 training stories" — but the whole 628 pool is inside coqa_abg_train, so it
LEAKS once training scales. This v2 sources coqa_abg_test.json, which has 0 overlap with the 628
pool by construction (different CoQA split), and keeps only the stories marked ' : no'
(non-temporal) in story_ids_test_ambiguous.txt. Both classes, same quality filter + serialization.

Writes ./data/test_v2_abgtest.jsonl + ./data/test_v2_manifest.json.
Run from the ambiguity_detection dir:  python build_abg_test_v2.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

# Reuse identical serialization + filters from the original test builder.
from build_abg_test import build_example, norm, degenerate_reason, OUT_DIR, CTX  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[4]
ABG_TEST = REPO_ROOT / "src" / "data" / "external" / "coqa_abg_test.json"
INDEX = REPO_ROOT / "src" / "data" / "external" / "story_ids_test_ambiguous.txt"
POOL = REPO_ROOT / "src" / "data" / "interim" / "coqa_abg_ambiguous_stories.json"


def kept_ids():
    """Story ids marked ' : no' (non-temporal) in the verified index."""
    ids = []
    for ln in INDEX.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split(":", 1)
        if len(parts) == 2 and parts[1].strip().lower() == "no":
            ids.append(parts[0].strip())
    return set(ids)


def main():
    keep = kept_ids()
    pool = {d["story_id"] for d in json.loads(POOL.read_bytes().decode("utf-8"))}
    assert keep.isdisjoint(pool), f"LEAKAGE: {len(keep & pool)} kept stories overlap the 628 pool"

    abg = json.loads(ABG_TEST.read_bytes().decode("utf-8"))["data"]
    examples, dropped, raw = [], Counter(), 0
    for e in abg:
        if e["id"].split("|")[0] not in keep:
            continue
        raw += 1
        if not norm(e.get("target_turn", {}).get("question", "")):
            dropped["no_target_question"] += 1
            continue
        if e["ambiguity"] == "ambiguous":
            reason = degenerate_reason(e)
            if reason:
                dropped[reason] += 1
                continue
        examples.append(build_example(e))

    examples.sort(key=lambda x: x["dialogue_id"])
    for ex in examples:
        assert ex["story_id"] in keep
        assert ex["story_id"] not in pool, f"LEAKAGE: {ex['story_id']}"
        assert ex["input_text"].startswith(CTX)
        assert ex["label"] in (0, 1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "test_v2_abgtest.jsonl", "w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")

    n_pos = sum(e["label"] for e in examples)
    manifest = {
        "source": "coqa_abg_test.json (Abg-CoQA held-out / CoQA dev split)",
        "index": "story_ids_test_ambiguous.txt (kept = ' : no' non-temporal, human-verified)",
        "kept_stories": len(keep),
        "stories_with_examples": len({e["story_id"] for e in examples}),
        "raw_entries": raw, "kept": len(examples),
        "dropped_total": sum(dropped.values()), "dropped_by_reason": dict(dropped),
        "positives": n_pos, "negatives": len(examples) - n_pos,
        "positive_rate": round(n_pos / len(examples), 4) if examples else 0,
        "leakage_overlap_with_628_pool": len(keep & pool),
        "quality_filter": "drop ambiguous entry if <2 branches or any Unknown org_ans/clr_ans",
    }
    (OUT_DIR / "test_v2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"\nWrote {len(examples)} examples to {OUT_DIR / 'test_v2_abgtest.jsonl'}")


if __name__ == "__main__":
    main()
