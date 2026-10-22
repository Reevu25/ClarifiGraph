"""Build the real + synthetic CANDIDATE POOLS for the matched real-vs-synthetic experiment.

Spec: MATCHED_EVAL_SETUP.md, Steps 0-1 (the deterministic half).

A pool holds EVERY candidate dialogue for every story in P, each tagged with a dialogue_id and
expanded to one row per user turn. The notebook later draws ONE dialogue per story per seed and
uses the rows already stored here -- nothing is re-derived at runtime.

  P = first 400 ids of story_ids_batch_combined_no.txt   (non-temporal, the scaling axis)
      AND the story has >= 1 non-empty synthetic record
      AND the story has >= 1 'ambiguous' real entry surviving DUP_SKIP
    -> 312 stories

  REAL  candidate = one 'ambiguous' entry of coqa_abg_train.json (minus DUP_SKIP).
                    dialogue_id = the full entry id "<story>|<target_turn_id>|<history_len>".
                    history_turns -> 0, target_turn -> 1.
                    story text from entry["story"].
  SYN   candidate = one record (= one relation) of outputs/collapsed_datasets/.
                    dialogue_id = "<story_id>::<target_relation>".
                    branches[0].prior_turns user turns -> 0, ambiguous_user_question -> 1.
                    (prior_turns is branch-independent, so branch 0 is enough.)
                    story text from outputs/stories/story_<id>.txt.

DUP_SKIP: the real entries whose target question text repeats one of their OWN history turns.
Those are the only genuine label conflicts on the training side (same input, labels 0 and 1
inside one dialogue), so the whole candidate is dropped. Derived here, then asserted against
the 5 ids recorded in the plan.

A POOL IS NOT A DATASET -- never dedupe it. The same question legitimately appears under
several dialogue_ids. Drawing one dialogue per story is what makes a clean training set.

VAL POOLS (Exp 17). Exp 16 carved val out of the sampled training dialogue, so val sat at
39-45% positive against a 21.1% test and the val-tuned threshold transferred badly. Val is now
built with the TEST recipe -- take EVERYTHING those stories contain, then Max-collapse:

  val_pool_real : every entry of the story -> history + target + clarification_turn clr_ans,
                  same quality filter as the test, Max on (story_id, text).
  val_pool_syn  : every record of the story -> prior user turns + ambiguous question +
                  branch replies (recursive; a reply that leads to a further clarification is
                  labelled 1), Max on (story_id, text).

The notebook slices these by the seed's held-out val stories. Val stories stay a seeded 10% of P,
shared by both arms, exactly as in Exp 16 -- only WHAT those stories produce has changed.
Branch replies enter VAL only; training pools are untouched.

Run from anywhere:   python evaluation/phase2/code/dataset_prep/build_qonly_pools.py
Writes (under outputs/phase2/) data_qonly/{real,syn}_pool.jsonl, data_qonly/{real,syn}_val_pool.jsonl,
data_qonly/master_ids.txt (the 474-id ordered list, so the notebook slices its own scales with
ids[:N]) + data_qonly/pools_manifest.json
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
MASTER = REPO_ROOT / "data" / "dataset-prep" / "non-temporal_curation" / "story_ids_batch_combined_no.txt"
ABG_TRAIN = REPO_ROOT / "data" / "external" / "coqa_abg_train.json"
COLLAPSED_DIR = REPO_ROOT / "outputs" / "collapsed_datasets"
STORIES_DIR = REPO_ROOT / "outputs" / "stories"
OUT_DIR = REPO_ROOT / "outputs" / "phase2" / "data_qonly"

CTX, USR = "[CTX]", "[USR]"
SCALE_MAX = 400   # synthetic generation never ran past this; P saturates at 312

# Expected shapes from the plan -- asserted so a silent data change is caught here.
EXPECT_DUP_SKIP = {
    "33lkr6a5kekyskkbs5mtn6qxnv8t1d|20|2",
    "3f1567xtnw53p9vefe7rx7xt10u9ql|12|1",
    "3ftf2t8wlri896r0rn6xpwffosj9we|6|2",
    "3x0h8uuit1oqelnz0t6o6rk5hncwsv|5|1",
    "3zdad0o1t1d6il54zy70ifuysdoxtg|12|1",
}
EXPECT = {"pool_stories": 312,
          "real_dialogues": 367, "real_rows": 820,
          "syn_dialogues": 846, "syn_rows": 2197}
EXPECT_VAL = {"real_val_rows": 1949, "syn_val_rows": 4119}
# |P| per scale, for the notebook's tripwire assert.
EXPECT_SCALE_SIZES = {100: 82, 150: 126, 200: 167, 250: 209, 300: 250, 350: 282, 400: 312}


def norm(text):
    return " ".join(str(text).split())


def master_ids():
    return [t.strip() for t in MASTER.read_text(encoding="utf-8").split() if t.strip()]


def load_synthetic():
    """{story_id: [records]} for every non-empty collapsed dataset."""
    out = {}
    for path in sorted(COLLAPSED_DIR.glob("collapsed_dataset_*.json")):
        records = json.loads(path.read_text(encoding="utf-8"))
        if records:
            out[path.stem[len("collapsed_dataset_"):]] = records
    return out


def find_dup_skip(entries_by_story):
    """Ambiguous entries whose target question repeats one of their own history questions."""
    bad = set()
    for entries in entries_by_story.values():
        for e in entries:
            if e["ambiguity"] != "ambiguous":
                continue
            history = [norm(h.get("question", "")) for h in e.get("history_turns", [])]
            if norm(e["target_turn"].get("question", "")) in history:
                bad.add(e["id"])
    return bad


def real_candidates(entries, dup_skip):
    return [e for e in entries if e["ambiguity"] == "ambiguous" and e["id"] not in dup_skip]


def real_rows(entry, story_text):
    """One row per user turn of a real dialogue."""
    sid = entry["id"].split("|")[0]
    rows = []
    for h in sorted(entry.get("history_turns", []), key=lambda t: t.get("turn_id", 0)):
        rows.append((sid, entry["id"], h.get("turn_id"), 0, norm(h.get("question", ""))))
    target = entry["target_turn"]
    rows.append((sid, entry["id"], target.get("turn_id"), 1, norm(target.get("question", ""))))
    return [to_row(*r, story_text=story_text) for r in rows]


def syn_rows(record, story_text):
    """One row per user turn of a synthetic dialogue (= one relation)."""
    sid = record["story_id"]
    dialogue_id = f"{sid}::{record['target_relation']}"
    branches = record.get("branches", [])
    prior = branches[0].get("prior_turns", []) if branches else []
    rows, turn_id = [], 0
    for turn in prior:
        if turn.get("speaker") != "user":
            continue
        rows.append((sid, dialogue_id, turn_id, 0, norm(turn.get("text", ""))))
        turn_id += 1
    rows.append((sid, dialogue_id, turn_id, 1, norm(record["ambiguous_user_question"])))
    return [to_row(*r, story_text=story_text) for r in rows]


def to_row(story_id, dialogue_id, turn_id, label, question, story_text):
    return {"story_id": story_id, "dialogue_id": dialogue_id, "turn_id": turn_id,
            "label": label, "target_only_text": f"{CTX} {story_text}\n{USR} {question}"}


def degenerate(entry):
    """The TEST quality filter, mirrored here so val has the same shape as test."""
    answers = entry.get("clarification_turn", {}).get("answers", [])
    if len(answers) < 2:
        return True
    for a in answers:
        for key in ("org_ans", "clr_ans"):
            if str(a.get(key, "")).strip().lower() == "unknown":
                return True
    return False


def real_val_rows(entries, story_text):
    """Test recipe on one story's REAL entries: every user turn, Max-collapsed."""
    groups = defaultdict(list)
    for e in entries:
        if e["ambiguity"] == "ambiguous" and degenerate(e):
            continue
        sid = e["id"].split("|")[0]
        for h in sorted(e.get("history_turns", []), key=lambda t: t.get("turn_id", 0)):
            groups[(sid, norm(h.get("question", "")))].append(0)
        groups[(sid, norm(e["target_turn"].get("question", "")))].append(
            1 if e["ambiguity"] == "ambiguous" else 0)
        for a in (e.get("clarification_turn") or {}).get("answers", []):
            text = norm(a.get("clr_ans", ""))
            if text:
                groups[(sid, text)].append(0)
    return collapse_max(groups, story_text)


def syn_val_rows(records, story_text):
    """Same idea on one story's SYNTHETIC records: every user turn incl. branch replies."""
    groups = defaultdict(list)
    for r in records:
        sid = r["story_id"]
        branches = r.get("branches", [])
        prior = branches[0].get("prior_turns", []) if branches else []
        for turn in prior:
            if turn.get("speaker") == "user":
                groups[(sid, norm(turn.get("text", "")))].append(0)
        groups[(sid, norm(r["ambiguous_user_question"]))].append(1)

        def walk(b):
            # a reply that leads to a further clarification is itself ambiguous
            label = 1 if (b.get("clarification_question") and b.get("branches")) else 0
            text = norm(b.get("reply", ""))
            if text:
                groups[(sid, text)].append(label)
            for nb in b.get("branches", []) or []:
                walk(nb)

        for b in branches:
            walk(b)
    return collapse_max(groups, story_text)


def collapse_max(groups, story_text):
    """One row per (story_id, text), label = max -- identical rule to the test builder."""
    out = []
    for (sid, text), labels in groups.items():
        out.append({"story_id": sid, "label": max(labels),
                    "target_only_text": f"{CTX} {story_text[sid]}\n{USR} {text}"})
    return out


def write_rows(name, rows, key):
    rows.sort(key=key)
    with open(OUT_DIR / f"{name}.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def val_stats(rows):
    pos = sum(r["label"] for r in rows)
    return {"rows": len(rows), "positives": pos, "negatives": len(rows) - pos,
            "positive_rate": round(pos / len(rows), 4) if rows else 0,
            "stories": len({r["story_id"] for r in rows})}


def write_pool(name, rows):
    rows.sort(key=lambda r: (r["story_id"], r["dialogue_id"], r["turn_id"]))
    with open(OUT_DIR / f"{name}.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def stats(rows):
    pos = sum(r["label"] for r in rows)
    dialogues = {r["dialogue_id"] for r in rows}
    per_story = Counter()
    for d in {(r["story_id"], r["dialogue_id"]) for r in rows}:
        per_story[d[0]] += 1
    return {"rows": len(rows), "positives": pos, "negatives": len(rows) - pos,
            "dialogues": len(dialogues), "stories": len({r["story_id"] for r in rows}),
            "dialogues_per_story": dict(sorted(Counter(per_story.values()).items()))}


def main():
    ids = master_ids()
    scale_slice = set(ids[:SCALE_MAX])

    entries_by_story = defaultdict(list)
    for e in json.loads(ABG_TRAIN.read_text(encoding="utf-8"))["data"]:
        entries_by_story[e["id"].split("|")[0]].append(e)

    synthetic = load_synthetic()

    dup_skip = find_dup_skip({s: v for s, v in entries_by_story.items() if s in set(ids)})
    assert dup_skip == EXPECT_DUP_SKIP, (
        f"DUP_SKIP drifted.\n  derived: {sorted(dup_skip)}\n  plan   : {sorted(EXPECT_DUP_SKIP)}")

    pool_stories = sorted(
        s for s in scale_slice
        if s in synthetic and real_candidates(entries_by_story.get(s, []), dup_skip))

    real, syn, real_val, syn_val = [], [], [], []
    for sid in pool_stories:
        story_text = norm(entries_by_story[sid][0]["story"])
        # sanity: real and synthetic must share the identical [CTX] half
        txt_path = STORIES_DIR / f"story_{sid}.txt"
        assert txt_path.exists(), f"missing {txt_path}"
        assert norm(txt_path.read_text(encoding="utf-8")) == story_text, \
            f"story text mismatch for {sid}"
        for e in real_candidates(entries_by_story[sid], dup_skip):
            real += real_rows(e, story_text)
        for record in synthetic[sid]:
            syn += syn_rows(record, story_text)
        # val pools: EVERYTHING the story contains, test recipe (see module docstring)
        real_val += real_val_rows(entries_by_story[sid], {sid: story_text})
        syn_val += syn_val_rows(synthetic[sid], {sid: story_text})

    # --- guards ---
    for rows in (real, syn):
        for r in rows:
            assert r["target_only_text"].startswith(CTX + " ")
            assert f"\n{USR} " in r["target_only_text"]
            assert r["label"] in (0, 1)
    real_stats, syn_stats = stats(real), stats(syn)
    rv, sv = val_stats(real_val), val_stats(syn_val)
    for rows in (real_val, syn_val):
        for r in rows:
            assert r["target_only_text"].startswith(CTX + " ")
            assert r["label"] in (0, 1)
    got_val = {"real_val_rows": rv["rows"], "syn_val_rows": sv["rows"]}
    if EXPECT_VAL:
        for k, want in EXPECT_VAL.items():
            assert got_val[k] == want, f"{k}: got {got_val[k]}, plan says {want}"
    # exactly one positive per dialogue, both sources
    assert real_stats["positives"] == real_stats["dialogues"]
    assert syn_stats["positives"] == syn_stats["dialogues"]
    got = {"pool_stories": len(pool_stories),
           "real_dialogues": real_stats["dialogues"], "real_rows": real_stats["rows"],
           "syn_dialogues": syn_stats["dialogues"], "syn_rows": syn_stats["rows"]}
    for k, want in EXPECT.items():
        assert got[k] == want, f"{k}: got {got[k]}, plan says {want}"
    # |P| per scale must match the plan (this is what the notebook asserts too)
    scale_sizes = {}
    for n in sorted(EXPECT_SCALE_SIZES):
        sl = set(ids[:n])
        scale_sizes[n] = len([s for s in pool_stories if s in sl])
    assert scale_sizes == EXPECT_SCALE_SIZES, f"{scale_sizes} != {EXPECT_SCALE_SIZES}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_pool("real_pool", real)
    write_pool("syn_pool", syn)
    vkey = lambda r: (r["story_id"], r["target_only_text"])
    write_rows("real_val_pool", real_val, vkey)
    write_rows("syn_val_pool", syn_val, vkey)
    # Ship the master ordered id list so the notebook can slice its own scales
    # (ids[:N] is exactly what make_scale_ids.py does) -- one file, no sync risk.
    (OUT_DIR / "master_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    manifest = {
        "pool_definition": "first 400 ids of story_ids_batch_combined_no.txt, intersected with "
                            "(synthetic has >=1 record) and (real has >=1 ambiguous entry after DUP_SKIP)",
        "warning": "A POOL IS NOT A DATASET -- never dedupe it. Every candidate dialogue is present; "
                    "the notebook draws exactly one per story per seed.",
        "dup_skip": sorted(dup_skip),
        "dup_skip_reason": "target question text repeats one of the entry's own history turns "
                            "-> same input with labels 0 and 1 inside one dialogue",
        "quality_filter": "NOT applied to the real training side (matches build_abg_train.py; "
                           "the filter is TEST-only, see build_qonly_test.py)",
        "scale_axis": "scale_ids/<N>.txt = first N of the master list; the notebook intersects "
                       "with the pool stories at runtime",
        "pool_stories": len(pool_stories),
        "stories_per_scale": scale_sizes,
        "real": real_stats,
        "syn": syn_stats,
        "val_pools": {
            "recipe": "TEST recipe -- every entry/record of the story, every user turn "
                       "(real: +clarification_turn clr_ans; syn: +branch replies, recursive), "
                       "Max on (story_id, text). Branch replies are VAL-ONLY; training is untouched.",
            "sliced_by": "the notebook restricts these to the seed's held-out val stories",
            "real": rv,
            "syn": sv,
        },
    }
    (OUT_DIR / "pools_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    print(f"\nWrote {real_stats['rows']} real + {syn_stats['rows']} syn rows to {OUT_DIR}")


if __name__ == "__main__":
    main()
