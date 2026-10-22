"""Build the FULL-CONTEXT training + val pools for the matched real-vs-synthetic experiment.

Full-context companion to build_qonly_pools.py. Story pool P, DUP_SKIP, the matched-dialogue
design and every count are IDENTICAL -- only the serialization changes:

  input_text = [CTX] story
               [USR] q1  [ASST] a1   ... every turn preceding the judged one ...
               [USR] q_k              <- the user turn being judged, always last

TRAINING POOLS (real_fc_pool / syn_fc_pool)
  Every candidate dialogue, one row per user turn, prefix growing turn by turn.
  NO branch turns -- training stays exactly as Exp 16/17 had it (history + target only), so the
  matched comparison is unchanged and only the input representation differs.
  Row counts are therefore identical to the question-only pools: 820 real / 2,197 syn.

VAL POOLS (real_fc_val_pool / syn_fc_val_pool)
  Test recipe: EVERYTHING the story contains, branch turns included, then deduplicated on
  (story_id, input_text) with ANNOTATION WINS -- a row whose source is "target" carries a real
  Abg-CoQA label and beats a "history"/"clr_ans" row labelled 0 by assumption.

PARALLEL BRANCHES. Sibling replies answer the SAME clarification, so they share one prefix and
are never chained. #examples from branches == #replies. Nested synthetic branches DO chain: a
child reply genuinely follows its parent reply and that parent's clarification.

Run from anywhere:   python evaluation/phase2/code/dataset_prep/build_fullctx_pools.py
Writes (under outputs/phase2/) data_fullctx/{real,syn}_fc_pool.jsonl, data_fullctx/{real,syn}_fc_val_pool.jsonl,
data_fullctx/master_ids.txt + data_fullctx/fc_pools_manifest.json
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
OUT_DIR = REPO_ROOT / "outputs" / "phase2" / "data_fullctx"

CTX, USR, ASST = "[CTX]", "[USR]", "[ASST]"
SCALE_MAX = 400

EXPECT_DUP_SKIP = {
    "33lkr6a5kekyskkbs5mtn6qxnv8t1d|20|2",
    "3f1567xtnw53p9vefe7rx7xt10u9ql|12|1",
    "3ftf2t8wlri896r0rn6xpwffosj9we|6|2",
    "3x0h8uuit1oqelnz0t6o6rk5hncwsv|5|1",
    "3zdad0o1t1d6il54zy70ifuysdoxtg|12|1",
}
# training pools must match the question-only ones row for row -- same occurrences
EXPECT = {"pool_stories": 312, "real_dialogues": 367, "real_rows": 820,
          "syn_dialogues": 846, "syn_rows": 2197}
EXPECT_SCALE_SIZES = {100: 82, 150: 126, 200: 167, 250: 209, 300: 250, 350: 282, 400: 312}


def norm(text):
    return " ".join(str(text).split())


def master_ids():
    return [t.strip() for t in MASTER.read_text(encoding="utf-8").split() if t.strip()]


def load_synthetic():
    out = {}
    for path in sorted(COLLAPSED_DIR.glob("collapsed_dataset_*.json")):
        records = json.loads(path.read_text(encoding="utf-8"))
        if records:
            out[path.stem[len("collapsed_dataset_"):]] = records
    return out


def find_dup_skip(entries_by_story):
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


def degenerate(entry):
    """The TEST quality filter, mirrored so val has the same shape as test."""
    answers = entry.get("clarification_turn", {}).get("answers", [])
    if len(answers) < 2:
        return True
    for a in answers:
        for key in ("org_ans", "clr_ans"):
            if str(a.get(key, "")).strip().lower() == "unknown":
                return True
    return False


def real_turns(entry, story_text, branches):
    """(turn_id, input_text, label, source) per user turn. branches=False for training."""
    rows, ctx = [], [f"{CTX} {story_text}"]
    for h in sorted(entry.get("history_turns", []), key=lambda t: t.get("turn_id", 0)):
        q = norm(h.get("question", ""))
        rows.append((h.get("turn_id"), "\n".join(ctx + [f"{USR} {q}"]), 0, "history"))
        ctx.append(f"{USR} {q}")
        ctx.append(f"{ASST} {norm(h.get('answer', ''))}")
    target = entry["target_turn"]
    tid, tq = target.get("turn_id"), norm(target.get("question", ""))
    rows.append((tid, "\n".join(ctx + [f"{USR} {tq}"]),
                 1 if entry["ambiguity"] == "ambiguous" else 0, "target"))
    if branches:
        clar = entry.get("clarification_turn") or {}
        cq = norm(clar.get("question", ""))
        shared = ctx + [f"{USR} {tq}"] + ([f"{ASST} {cq}"] if cq else [])
        for a in clar.get("answers", []):
            reply = norm(a.get("clr_ans", ""))
            if reply:
                rows.append((tid, "\n".join(shared + [f"{USR} {reply}"]), 0, "clr_ans"))
    return rows


def syn_turns(record, story_text, branches):
    """Same for one synthetic record (= one relation)."""
    rows, ctx = [], [f"{CTX} {story_text}"]
    brs = record.get("branches", [])
    prior = brs[0].get("prior_turns", []) if brs else []
    turn_id, i = 0, 0
    while i < len(prior):
        if prior[i].get("speaker") != "user":
            i += 1
            continue
        q = norm(prior[i].get("text", ""))
        rows.append((turn_id, "\n".join(ctx + [f"{USR} {q}"]), 0, "history"))
        ctx.append(f"{USR} {q}")
        if i + 1 < len(prior) and prior[i + 1].get("speaker") != "user":
            ctx.append(f"{ASST} {norm(prior[i + 1].get('text', ''))}")
        turn_id += 1
        i += 2

    aq = norm(record["ambiguous_user_question"])
    rows.append((turn_id, "\n".join(ctx + [f"{USR} {aq}"]), 1, "target"))
    if not branches:
        return rows

    cq = norm(record.get("clarification_question") or "")
    shared = ctx + [f"{USR} {aq}"] + ([f"{ASST} {cq}"] if cq else [])

    def walk(prefix, branch, depth):
        # siblings share `prefix` and never chain; a nested branch chains onto its parent
        reply = norm(branch.get("reply", ""))
        if not reply:
            return
        label = 1 if (branch.get("clarification_question") and branch.get("branches")) else 0
        rows.append((depth, "\n".join(prefix + [f"{USR} {reply}"]), label, "clr_ans"))
        nested_q = norm(branch.get("clarification_question") or "")
        child_prefix = prefix + [f"{USR} {reply}"] + ([f"{ASST} {nested_q}"] if nested_q else [])
        for nb in branch.get("branches", []) or []:
            walk(child_prefix, nb, depth + 1)

    for b in brs:
        walk(shared, b, turn_id + 1)
    return rows


def collapse(rows):
    """Dedup on (story_id, input_text). An annotation beats an assumption."""
    groups = defaultdict(list)
    for sid, tid, text, label, source in rows:
        groups[(sid, text)].append((tid, label, source))
    out = []
    for (sid, text), g in groups.items():
        annotated = {lab for _, lab, src in g if src == "target"}
        assert len(annotated) <= 1, f"two annotations disagree on one input: {annotated}"
        label = annotated.pop() if annotated else 0
        out.append({"story_id": sid, "label": label, "input_text": text})
    return out, len(rows) - len(out)


def write_rows(name, rows, key):
    rows.sort(key=key)
    with open(OUT_DIR / f"{name}.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def stats(rows):
    pos = sum(r["label"] for r in rows)
    return {"rows": len(rows), "positives": pos, "negatives": len(rows) - pos,
            "positive_rate": round(pos / len(rows), 4) if rows else 0,
            "stories": len({r["story_id"] for r in rows}),
            **({"dialogues": len({r["dialogue_id"] for r in rows})} if rows and "dialogue_id" in rows[0] else {})}


def main():
    ids = master_ids()
    scale_slice = set(ids[:SCALE_MAX])

    entries_by_story = defaultdict(list)
    for e in json.loads(ABG_TRAIN.read_text(encoding="utf-8"))["data"]:
        entries_by_story[e["id"].split("|")[0]].append(e)
    synthetic = load_synthetic()

    dup_skip = find_dup_skip({s: v for s, v in entries_by_story.items() if s in set(ids)})
    assert dup_skip == EXPECT_DUP_SKIP, f"DUP_SKIP drifted: {sorted(dup_skip)}"

    pool_stories = sorted(
        s for s in scale_slice
        if s in synthetic and real_candidates(entries_by_story.get(s, []), dup_skip))

    real, syn = [], []
    real_val_raw, syn_val_raw = [], []
    for sid in pool_stories:
        story_text = norm(entries_by_story[sid][0]["story"])
        txt_path = STORIES_DIR / f"story_{sid}.txt"
        assert txt_path.exists() and norm(txt_path.read_text(encoding="utf-8")) == story_text, \
            f"story text mismatch for {sid}"

        # --- TRAINING pools: candidate dialogues, no branch turns ---
        for e in real_candidates(entries_by_story[sid], dup_skip):
            for tid, text, label, _src in real_turns(e, story_text, branches=False):
                real.append({"story_id": sid, "dialogue_id": e["id"], "turn_id": tid,
                             "label": label, "input_text": text})
        for r in synthetic[sid]:
            did = f"{sid}::{r['target_relation']}"
            for tid, text, label, _src in syn_turns(r, story_text, branches=False):
                syn.append({"story_id": sid, "dialogue_id": did, "turn_id": tid,
                            "label": label, "input_text": text})

        # --- VAL pools: test recipe, branch turns included ---
        for e in entries_by_story[sid]:
            if e["ambiguity"] == "ambiguous" and degenerate(e):
                continue
            for tid, text, label, src in real_turns(e, story_text, branches=True):
                real_val_raw.append((sid, tid, text, label, src))
        for r in synthetic[sid]:
            for tid, text, label, src in syn_turns(r, story_text, branches=True):
                syn_val_raw.append((sid, tid, text, label, src))

    real_val, rv_collapsed = collapse(real_val_raw)
    syn_val, sv_collapsed = collapse(syn_val_raw)

    # --- guards ---
    for rows in (real, syn, real_val, syn_val):
        for r in rows:
            assert r["input_text"].startswith(CTX + " ")
            assert r["input_text"].rsplit("\n", 1)[-1].startswith(USR + " "), "judged turn last"
            assert r["label"] in (0, 1)
    rs, ss = stats(real), stats(syn)
    assert rs["positives"] == rs["dialogues"], "one positive per real training dialogue"
    assert ss["positives"] == ss["dialogues"], "one positive per synthetic training dialogue"
    got = {"pool_stories": len(pool_stories), "real_dialogues": rs["dialogues"],
           "real_rows": rs["rows"], "syn_dialogues": ss["dialogues"], "syn_rows": ss["rows"]}
    for k, want in EXPECT.items():
        assert got[k] == want, f"{k}: got {got[k]}, question-only pool says {want}"
    scale_sizes = {n: len([s for s in pool_stories if s in set(ids[:n])])
                   for n in sorted(EXPECT_SCALE_SIZES)}
    assert scale_sizes == EXPECT_SCALE_SIZES, f"{scale_sizes} != {EXPECT_SCALE_SIZES}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tkey = lambda r: (r["story_id"], r["dialogue_id"], r["turn_id"])
    vkey = lambda r: (r["story_id"], r["input_text"])
    write_rows("real_fc_pool", real, tkey)
    write_rows("syn_fc_pool", syn, tkey)
    write_rows("real_fc_val_pool", real_val, vkey)
    write_rows("syn_fc_val_pool", syn_val, vkey)
    (OUT_DIR / "master_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    manifest = {
        "serialization": "[CTX] story, then every preceding turn, judged USER turn last",
        "training_pools": "candidate dialogues, history + target only -- NO branch turns, so the "
                           "matched design is byte-for-byte the question-only one and row counts match",
        "val_pools": "test recipe: everything the story contains incl. branch turns, deduplicated "
                      "on (story_id, input_text) with ANNOTATION WINS",
        "parallel_branches": "sibling replies share one prefix and never chain; nested synthetic "
                              "branches do chain onto their parent",
        "warning": "A TRAINING POOL IS NOT A DATASET -- never dedupe it; the notebook draws one "
                    "dialogue per story per seed.",
        "dup_skip": sorted(dup_skip),
        "pool_stories": len(pool_stories),
        "stories_per_scale": scale_sizes,
        "real_train_pool": rs, "syn_train_pool": ss,
        "real_val_pool": {**stats(real_val), "rows_collapsed": rv_collapsed},
        "syn_val_pool": {**stats(syn_val), "rows_collapsed": sv_collapsed},
    }
    (OUT_DIR / "fc_pools_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"\nWrote train {rs['rows']}/{ss['rows']} and val {len(real_val)}/{len(syn_val)} rows to {OUT_DIR}")


if __name__ == "__main__":
    main()
