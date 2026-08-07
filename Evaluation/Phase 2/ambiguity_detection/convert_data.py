"""Convert collapsed_datasets/ into per-user-turn ambiguity-classification examples.

Implements the data-conversion placeholder of
`Evaluation/Phase 2/ambiguity_detection_plan.md` (S4.2).

Trajectory scope + positional de-confounding:
  For each relation we build ONE linear trajectory and emit one example per user
  turn along it (input truncated at that turn, so the target is always last).
  The trajectory keeps the required prior->ambiguous->reply ORDER, but two knobs
  break the "conversation depth predicts the label" shortcut (empirically, the
  ambiguous turn was ALWAYS the deepest -> a turn-counter separated the classes):

  1. Prior-turn depth jitter — keep a deterministic j in [0, K] of the (branch-
     independent) prior pairs (the j most recent), so the ambiguous question lands
     at a *varied* depth instead of always at depth K.
  2. One hard-negative reply — append the record's clarification turn + ONE
     sampled branch reply after the ambiguous question. The reply is a genuine
     unambiguous turn (the clarification resolved it) sitting DEEPER than the
     ambiguity, so the deepest turn in the data is a negative.

  Together, every depth bucket contains both classes and the deepest turn is
  negative, so no turn-count statistic separates the labels. Both knobs are
  seeded by (SEED, story_id, target_relation) -> fully reproducible.

Label rule (pipeline-derived, no human annotation):
  * prior-turn user questions  -> 0 (generated as unambiguous by Step 2a)
  * ambiguous opening question  -> 1 (always; every collapsed record is an
    ambiguity that survived Step 4)
  * sampled disambiguating reply -> 0 (resolved by the clarification), EXCEPT a
    reply whose own branch nests a further clarification (multi-hop) -> 1

Serialization (S5 of the plan):
  [CTX] {story text}
  [USR] ... / [ASST] ...   (target user turn always last)

Run from anywhere:  python convert_data.py
Outputs land in ./data next to this script.

Scaling override (see make_scale_ids.py / PIPELINE_RUNBOOK.md Stage 3): set CG_STORY_IDS_FILE
to a plain story-id list (one per line, e.g. scale_ids/200.txt) to restrict this run to a
scale checkpoint -- outputs/collapsed_datasets/ is a single, live, append-only directory (one
file per story, never pruned/rewritten), so a checkpoint is just a story-id filter over it, not
a separate copy. CG_OUTPUTS_DIR optionally points COLLAPSED_DIR/STORIES_DIR at a *different*
live outputs/ root (read directly, nothing copied) -- e.g. the main KG_Gen tree's outputs/,
if Stage 2 has advanced further there than this tree's local (possibly stale) copy.
CG_OUT_PREFIX (default "") tags output filenames by scale (e.g. "syn150_"), and CG_OUT_SUBDIR
(default "data") writes into a separate directory so a scale run never clobbers the plain
train.jsonl/val.jsonl. Unset any/all -> unchanged current behavior.
"""

import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

SEED = 42
# The real test split is built separately by build_abg_test.py (human-annotated
# Abg-CoQA). All synthetic data is therefore train/val only: index%10==9 -> val,
# everything else -> train (~90/10 by story). No synthetic test.jsonl is written.
SPLIT_PATTERN = {9: "val"}  # index % 10 -> split, else train

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
# CG_OUTPUTS_DIR: read a *different* live outputs/ root directly (no copy) -- e.g. the main
# KG_Gen tree's outputs/, which may be further ahead than this tree's local copy.
_OUTPUTS_ROOT = Path(os.environ["CG_OUTPUTS_DIR"]) if os.environ.get("CG_OUTPUTS_DIR") else (REPO_ROOT / "outputs")
COLLAPSED_DIR = _OUTPUTS_ROOT / "collapsed_datasets"  # single, live, append-only
STORIES_DIR = _OUTPUTS_ROOT / "stories"

# Scaling override: restrict to a story-id slice (a scale checkpoint) instead of copying
# any data. See make_scale_ids.py / PIPELINE_RUNBOOK.md Stage 3.
_IDS_FILE = os.environ.get("CG_STORY_IDS_FILE")
STORY_ID_FILTER = (set(Path(_IDS_FILE).read_text(encoding="utf-8").split()) if _IDS_FILE else None)
OUT_PREFIX = os.environ.get("CG_OUT_PREFIX", "")  # e.g. "syn150_" for a scale run
OUT_DIR = HERE / os.environ.get("CG_OUT_SUBDIR", "data")

CTX, USR, ASST = "[CTX]", "[USR]", "[ASST]"


def load_story_text(story_id: str) -> str:
    path = STORIES_DIR / f"story_{story_id}.txt"
    return " ".join(path.read_text(encoding="utf-8").split())


def _seeded_int(*parts):
    key = ":".join(str(p) for p in (SEED, *parts))
    return int(hashlib.md5(key.encode()).hexdigest(), 16)


def relation_emissions(record):
    """Yield (path, mode) emission jobs for one relation.

    path is a list of (role, text, label|None); mode is:
      * "per_user_turn" — emit one example per user turn (input truncated there)
      * "last_only"     — emit a single example for the last user turn only

    Two jobs per relation (see module docstring):
      1. main path = [ j most-recent prior pairs ] -> ambiguous question (label 1),
         emitted per user turn.  j is a seeded jitter in [0, K].
      2. hard-negative reply path = [ jr prior pairs ] -> ambiguous -> clarification
         -> sampled reply (label 0), emitted last-only.  jr is an INDEPENDENT seeded
         jitter in [0, K-1], so the reply lands at depth in [1, K] — never deeper
         than the deepest ambiguous turn (depth K). That keeps the deepest depth
         bucket mixed instead of pure-negative, so no turn-count separates classes.
    """
    sid, rel = record["story_id"], record["target_relation"]
    branches = record.get("branches", [])
    prior = branches[0].get("prior_turns", []) if branches else []
    k = len(prior) // 2  # number of (user, assistant) prior pairs

    def prior_seq(j):
        seq = []
        for turn in prior[2 * (k - j):]:  # the j pairs immediately preceding the ambiguity
            role = turn["speaker"]
            seq.append((role, turn["text"].strip(), 0 if role == "user" else None))
        return seq

    amb = ("user", record["ambiguous_user_question"].strip(), 1)

    j = _seeded_int("jit", sid, rel) % (k + 1)
    yield prior_seq(j) + [amb], "per_user_turn"

    if branches and k >= 1:  # need >=1 prior pair of headroom to keep reply depth <= K
        idx = _seeded_int("branch", sid, rel) % len(branches)
        b = branches[idx]
        reply = (b.get("reply") or "").strip()
        clar = (record.get("clarification_question") or "").strip()
        if reply and clar:
            jr = _seeded_int("replyjit", sid, rel) % k  # [0, K-1] -> reply depth [1, K]
            # A reply that itself nests a further clarification is still ambiguous.
            reply_label = 1 if (b.get("clarification_question") and b.get("branches")) else 0
            yield prior_seq(jr) + [amb, ("assistant", clar, None), ("user", reply, reply_label)], "last_only"


def serialize(story_text, turns):
    parts = [f"{CTX} {story_text}"]
    for role, text, _ in turns:
        marker = USR if role == "user" else ASST
        parts.append(f"{marker} {text}")
    return "\n".join(parts)


def expand(records_by_story, story_texts):
    """One example per user turn per path; global dedupe by full input_text."""
    examples = {}  # input_text -> example dict
    conflicts = 0
    dialogues = []

    for story_id, records in records_by_story.items():
        story_text = story_texts[story_id]
        for record in records:
            dialogue_id = f"{story_id}::{record['target_relation']}"
            for path, mode in relation_emissions(record):
                dialogues.append(
                    {
                        "dialogue_id": dialogue_id,
                        "story_id": story_id,
                        "mode": mode,
                        "turns": [
                            {"role": r, "text": t, **({"label": l} if l is not None else {})}
                            for r, t, l in path
                        ],
                    }
                )
                # which user-turn positions become examples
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
                            conflicts += 1
                            examples[input_text]["label"] = max(examples[input_text]["label"], label)
                        continue
                    examples[input_text] = {
                        "dialogue_id": dialogue_id,
                        "story_id": story_id,
                        "turn_index": user_turn_idx,
                        "label": label,
                        "input_text": input_text,
                        "target_only_text": target_only,
                        "target_text": text,
                    }
    return list(examples.values()), dialogues, conflicts


def assign_splits(examples):
    """Story-level split, stratified by per-story positive rate (S7 of the plan)."""
    per_story = defaultdict(lambda: [0, 0])  # story -> [n_pos, n_total]
    for ex in examples:
        per_story[ex["story_id"]][0] += ex["label"]
        per_story[ex["story_id"]][1] += 1

    def sort_key(story_id):
        pos, total = per_story[story_id]
        jitter = hashlib.md5(f"{SEED}:{story_id}".encode()).hexdigest()
        return (pos / total, jitter)

    ordered = sorted(per_story, key=sort_key)
    assignment = {s: SPLIT_PATTERN.get(i % 10, "train") for i, s in enumerate(ordered)}
    return assignment


def main():
    files = sorted(COLLAPSED_DIR.glob("collapsed_dataset_*.json"))
    if STORY_ID_FILTER is not None:
        files = [f for f in files if f.stem[len("collapsed_dataset_"):] in STORY_ID_FILTER]
    records_by_story = defaultdict(list)
    empty_files = 0
    for f in files:
        records = json.loads(f.read_text(encoding="utf-8"))
        if not records:
            empty_files += 1
            continue
        for r in records:
            records_by_story[r["story_id"]].append(r)

    story_texts = {s: load_story_text(s) for s in records_by_story}
    examples, dialogues, conflicts = expand(records_by_story, story_texts)
    assignment = assign_splits(examples)
    for ex in examples:
        ex["split"] = assignment[ex["story_id"]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = defaultdict(list)
    for ex in examples:
        splits[ex["split"]].append(ex)
    # Synthetic data is train/val only; the real test.jsonl is owned by build_abg_test.py
    # (do NOT write test.jsonl here or it would clobber the real Abg-CoQA test set).
    for name in ("train", "val"):
        with open(OUT_DIR / f"{OUT_PREFIX}{name}.jsonl", "w", encoding="utf-8") as fh:
            for ex in sorted(splits[name], key=lambda e: (e["dialogue_id"], e["turn_index"])):
                fh.write(json.dumps({k: v for k, v in ex.items() if k != "split"}, ensure_ascii=False) + "\n")

    with open(OUT_DIR / f"{OUT_PREFIX}dialogues.jsonl", "w", encoding="utf-8") as fh:
        for d in dialogues:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")

    manifest = {
        "seed": SEED,
        "collapsed_dir": str(COLLAPSED_DIR),
        "story_ids_file": _IDS_FILE, "story_id_filter_size": (len(STORY_ID_FILTER) if STORY_ID_FILTER is not None else None),
        "split_rule": "story-level, stratified by per-story positive rate, index%10: 9=val, else train (no synthetic test; real test = build_abg_test.py)",
        "stories": {name: sorted(s for s, sp in assignment.items() if sp == name) for name in ("train", "val")},
    }
    (OUT_DIR / f"{OUT_PREFIX}split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    stats = {"source_files": len(files), "empty_source_files": empty_files,
             "stories": len(records_by_story), "relations": sum(len(v) for v in records_by_story.values()),
             "dialogue_paths": len(dialogues), "label_conflicts_resolved_to_1": conflicts, "splits": {}}
    for name in ("train", "val"):
        exs = splits[name]
        n_pos = sum(e["label"] for e in exs)
        word_lens = sorted(len(e["input_text"].split()) for e in exs)
        pct = lambda p: word_lens[min(len(word_lens) - 1, int(p / 100 * len(word_lens)))] if word_lens else 0
        stats["splits"][name] = {
            "stories": len({e["story_id"] for e in exs}), "examples": len(exs),
            "positives": n_pos, "positive_rate": round(n_pos / len(exs), 4) if exs else 0,
            "word_len_p50": pct(50), "word_len_p95": pct(95), "word_len_p99": pct(99),
            "word_len_max": word_lens[-1] if word_lens else 0,
        }
    (OUT_DIR / f"{OUT_PREFIX}stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(json.dumps(stats, indent=2))
    print(f"\nWrote {sum(len(v) for v in splits.values())} examples to {OUT_DIR} (prefix={OUT_PREFIX!r})")


if __name__ == "__main__":
    main()
