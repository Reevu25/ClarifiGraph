"""V2 synthetic training data — FULL CONTEXT, no positional de-confounding.

Contrast with convert_data.py (V1):
  * V1: prior-turn depth *jitter* (keep j<=K priors) + one hard-negative reply, to break the
        depth->label shortcut. Trades away real context.
  * V2 (this file): keep ALL K prior turns for every ambiguous example (no jitter), and NO
        hard-negative reply. One trajectory per relation = [all K priors] -> ambiguous question,
        emitted one example per user turn (input truncated there). Same [CTX]/[USR]/[ASST]
        schema and same 79 stories, so it drops into the same notebook / same test.

Label rule (unchanged): prior-turn user questions -> 0, ambiguous opening question -> 1.
(No reply here, so no reply label.)

Split: reuses V1's split_manifest.json (identical train/val story partition) so the ONLY
variable between V1 and V2 is the trajectory construction.

Writes ./data/v2_train.jsonl, ./data/v2_val.jsonl, ./data/v2_stats.json.
Run from the ambiguity_detection dir:  python convert_data_v2.py
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
COLLAPSED_DIR = REPO_ROOT / "outputs" / "collapsed_datasets"
STORIES_DIR = REPO_ROOT / "outputs" / "stories"
OUT_DIR = HERE / "data"

CTX, USR, ASST = "[CTX]", "[USR]", "[ASST]"


def load_story_text(story_id: str) -> str:
    return " ".join((STORIES_DIR / f"story_{story_id}.txt").read_text(encoding="utf-8").split())


def relation_emissions(record):
    """One trajectory per relation: ALL K priors -> ambiguous question, emitted per user turn.
    No jitter, no hard-negative reply (the V2 design)."""
    branches = record.get("branches", [])
    prior = branches[0].get("prior_turns", []) if branches else []
    k = len(prior) // 2

    seq = []
    for turn in prior[2 * (k - k):]:  # all K pairs (== prior)
        role = turn["speaker"]
        seq.append((role, turn["text"].strip(), 0 if role == "user" else None))
    seq.append(("user", record["ambiguous_user_question"].strip(), 1))
    yield seq, "per_user_turn"


def serialize(story_text, turns):
    parts = [f"{CTX} {story_text}"]
    for role, text, _ in turns:
        parts.append(f"{USR if role == 'user' else ASST} {text}")
    return "\n".join(parts)


def expand(records_by_story, story_texts):
    examples = {}
    for story_id, records in records_by_story.items():
        story_text = story_texts[story_id]
        for record in records:
            dialogue_id = f"{story_id}::{record['target_relation']}"
            for path, mode in relation_emissions(record):
                user_positions = [i for i, (role, _, _) in enumerate(path) if role == "user"]
                emit_positions = user_positions if mode == "per_user_turn" else user_positions[-1:]
                for user_turn_idx, i in enumerate(user_positions):
                    if i not in emit_positions:
                        continue
                    role, text, label = path[i]
                    input_text = serialize(story_text, path[: i + 1])
                    target_only = f"{CTX} {story_text}\n{USR} {text}"
                    if input_text in examples:
                        if examples[input_text]["label"] != label:
                            examples[input_text]["label"] = max(examples[input_text]["label"], label)
                        continue
                    examples[input_text] = {
                        "dialogue_id": dialogue_id, "story_id": story_id,
                        "turn_index": user_turn_idx, "label": label,
                        "input_text": input_text, "target_only_text": target_only, "target_text": text,
                    }
    return list(examples.values())


def load_v1_split():
    man = json.loads((OUT_DIR / "split_manifest.json").read_text(encoding="utf-8"))
    assign = {}
    for name, lst in man["stories"].items():
        for s in lst:
            assign[s] = name
    return assign


def main():
    records_by_story = defaultdict(list)
    for f in sorted(COLLAPSED_DIR.glob("collapsed_dataset_*.json")):
        recs = json.loads(f.read_text(encoding="utf-8"))
        for r in recs:
            records_by_story[r["story_id"]].append(r)

    story_texts = {s: load_story_text(s) for s in records_by_story}
    examples = expand(records_by_story, story_texts)
    assignment = load_v1_split()  # identical partition to V1
    for ex in examples:
        ex["split"] = assignment.get(ex["story_id"], "train")

    splits = defaultdict(list)
    for ex in examples:
        splits[ex["split"]].append(ex)
    for name in ("train", "val"):
        with open(OUT_DIR / f"v2_{name}.jsonl", "w", encoding="utf-8") as fh:
            for ex in sorted(splits[name], key=lambda e: (e["dialogue_id"], e["turn_index"])):
                fh.write(json.dumps({k: v for k, v in ex.items() if k != "split"}, ensure_ascii=False) + "\n")

    stats = {"design": "V2 = full priors, no jitter, no hard-negative", "stories": len(records_by_story),
             "relations": sum(len(v) for v in records_by_story.values()), "splits": {}}
    for name in ("train", "val"):
        exs = splits[name]
        n_pos = sum(e["label"] for e in exs)
        wl = sorted(len(e["input_text"].split()) for e in exs)
        pct = lambda p: wl[min(len(wl) - 1, int(p / 100 * len(wl)))] if wl else 0
        stats["splits"][name] = {"stories": len({e["story_id"] for e in exs}), "examples": len(exs),
                                 "positives": n_pos, "positive_rate": round(n_pos / len(exs), 4) if exs else 0,
                                 "word_len_p95": pct(95), "word_len_p99": pct(99), "word_len_max": wl[-1] if wl else 0}
    (OUT_DIR / "v2_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"\nWrote {sum(len(v) for v in splits.values())} V2 examples (v2_train/v2_val) to {OUT_DIR}")


if __name__ == "__main__":
    main()
