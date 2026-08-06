"""V3 synthetic training data — FULL CONTEXT + matched-depth negatives (the DEBIASING_NOTES fix).

= V2 (full priors, no jitter, no hard-negative) POSITIVES + prior-question negatives from the 79
  ambiguity stories (ambiguous question -> label 1 at depth K),
+ MATCHED-DEPTH NEGATIVES from the unambiguous dialogues (outputs_unabg/, a subset of the same 79
  stories): each unambiguous K-prior question -> label 0 at depth K. Emitted per user turn.

So depth K now holds BOTH classes (ambiguous positives + unambiguous deep negatives) — the
"deepest-turn == ambiguous" shortcut dies from real counterexamples, while positives keep their
complete real context (no jitter). Split reuses V1's split_manifest (unambiguous stories are in the
79, so they inherit their story's split). Same [CTX]/[USR]/[ASST] schema + same real test.

Writes ./data/v3_train.jsonl, ./data/v3_val.jsonl, ./data/v3_stats.json.
Run from the ambiguity_detection dir:  python convert_data_v3.py
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
COLLAPSED_DIR = REPO_ROOT / "outputs" / "collapsed_datasets"
UNAMB_DIR = REPO_ROOT / "outputs_unabg" / "unamb_datasets"
STORIES_DIR = REPO_ROOT / "outputs" / "stories"
OUT_DIR = HERE / "data"

CTX, USR, ASST = "[CTX]", "[USR]", "[ASST]"


def load_story_text(sid):
    return " ".join((STORIES_DIR / f"story_{sid}.txt").read_text(encoding="utf-8").split())


def serialize(story, turns):
    parts = [f"{CTX} {story}"]
    for role, text, _ in turns:
        parts.append(f"{USR if role == 'user' else ASST} {text}")
    return "\n".join(parts)


def emit_record(record, label_q, story_texts, examples):
    """Full priors -> question(label_q), emitted per user turn (input truncated there)."""
    sid = record["story_id"]
    q = (record.get("ambiguous_user_question") or "").strip()
    if not q or sid not in story_texts:
        return
    branches = record.get("branches", [])
    prior = branches[0].get("prior_turns", []) if branches else []
    path = []
    for t in prior:
        role = t["speaker"]
        path.append((role, t["text"].strip(), 0 if role == "user" else None))
    path.append(("user", q, label_q))

    story = story_texts[sid]
    user_positions = [i for i, (r, _, _) in enumerate(path) if r == "user"]
    for uti, i in enumerate(user_positions):
        role, text, label = path[i]
        input_text = serialize(story, path[: i + 1])
        if input_text in examples:
            if examples[input_text]["label"] != label:
                examples[input_text]["label"] = max(examples[input_text]["label"], label)
            continue
        examples[input_text] = {
            "dialogue_id": f"{sid}::{record['target_relation']}", "story_id": sid,
            "turn_index": uti, "label": label, "input_text": input_text,
            "target_only_text": f"{CTX} {story}\n{USR} {text}", "target_text": text,
        }


def load_v1_split():
    man = json.loads((OUT_DIR / "split_manifest.json").read_text(encoding="utf-8"))
    return {s: name for name, lst in man["stories"].items() for s in lst}


def main():
    amb = defaultdict(list)
    for f in sorted(COLLAPSED_DIR.glob("collapsed_dataset_*.json")):
        for r in json.loads(f.read_text(encoding="utf-8")):
            amb[r["story_id"]].append(r)
    unamb = defaultdict(list)
    for f in sorted(UNAMB_DIR.glob("unamb_dataset_*.json")):
        for r in json.loads(f.read_text(encoding="utf-8")):
            unamb[r["story_id"]].append(r)
    story_texts = {s: load_story_text(s) for s in set(amb) | set(unamb)}

    examples = {}
    for sid, recs in amb.items():          # ambiguity: question -> label 1 (V2-style positives)
        for r in recs:
            emit_record(r, 1, story_texts, examples)
    n_after_amb = len(examples)
    for sid, recs in unamb.items():        # unambiguous: question -> label 0 (matched-depth negatives)
        for r in recs:
            emit_record(r, 0, story_texts, examples)
    print(f"ambiguity examples: {n_after_amb} | + matched-depth negatives: {len(examples) - n_after_amb}")

    assignment = load_v1_split()
    for ex in examples.values():
        ex["split"] = assignment.get(ex["story_id"], "train")

    splits = defaultdict(list)
    for ex in examples.values():
        splits[ex["split"]].append(ex)
    for name in ("train", "val"):
        with open(OUT_DIR / f"v3_{name}.jsonl", "w", encoding="utf-8") as fh:
            for ex in sorted(splits[name], key=lambda e: (e["dialogue_id"], e["turn_index"])):
                fh.write(json.dumps({k: v for k, v in ex.items() if k != "split"}, ensure_ascii=False) + "\n")

    # depth x label table (the de-confounding check): depth 2 should now hold BOTH classes
    depth = defaultdict(lambda: [0, 0])
    for ex in examples.values():
        depth[ex["input_text"].count(ASST)][ex["label"]] += 1
    print("\ndepth (#[ASST]) x label, all V3 examples:")
    for d in sorted(depth):
        neg, pos = depth[d]
        print(f"  depth {d}: {pos:3d} pos / {neg+pos:3d}  ({pos/(neg+pos):.0%} positive)")

    stats = {"design": "V3 = full priors (V2) + matched-depth negatives from outputs_unabg",
             "unamb_stories": len(unamb), "splits": {}}
    for name in ("train", "val"):
        exs = splits[name]; n_pos = sum(e["label"] for e in exs)
        stats["splits"][name] = {"stories": len({e["story_id"] for e in exs}), "examples": len(exs),
                                 "positives": n_pos, "positive_rate": round(n_pos / len(exs), 4) if exs else 0}
    (OUT_DIR / "v3_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n" + json.dumps(stats, indent=2))
    print(f"\nWrote {sum(len(v) for v in splits.values())} V3 examples (v3_train/v3_val) to {OUT_DIR}")


if __name__ == "__main__":
    main()
