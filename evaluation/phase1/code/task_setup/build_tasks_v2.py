#!/usr/bin/env python3
"""
Build STRUCTURED Label Studio tasks for rubric v2.

Layout (relative to --root, default the repo root): outputs/stories/story_{id}.txt
                             outputs/collapsed_datasets/collapsed_dataset_{id}.json
Writes <--out>/tasks.json (default evaluation/phase1/data/task_setup/).

Each task carries SEPARATE fields (story / priors / query / clarification /
branches) so the v2 config can style each in its own panel.

Story selection:
  --skip N        skip the first N story ids (already labelled earlier)
  --stories N     then take the next N story ids
  --max-tasks N   cap the TOTAL number of tasks (dialogues) produced

Usage (your case): skip the first 20, take the next 25, cap at 50 tasks:
  python evaluation/phase1/code/task_setup/build_tasks_v2.py  --id-file data/dataset-prep/non-temporal_curation/story_ids_batch_combined_no.txt  --skip 20 --stories 25 --max-tasks 50
"""

import argparse, json, os

PHASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(PHASE, "..", ".."))


def load_ids(path):
    raw = open(path, encoding="utf-8").read().strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, list):
            out = [
                (
                    x.strip()
                    if isinstance(x, str)
                    else str(x.get("story_id") or x.get("id") or "").strip()
                )
                for x in obj
            ]
            return [x for x in out if x]
    except json.JSONDecodeError:
        pass
    return [l.strip() for l in raw.splitlines() if l.strip() and not l.startswith("#")]


def load_dialogues(path):
    obj = json.load(open(path, encoding="utf-8"))
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        if "ambiguous_user_question" in obj or "branches" in obj:
            return [obj]
        for v in obj.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return v
    return []


def read_story(d, sid):
    p = os.path.join(d, f"story_{sid}.txt")
    return (
        open(p, encoding="utf-8").read().strip()
        if os.path.exists(p)
        else "(story file missing)"
    )


def fmt_priors(dlg):
    br = dlg.get("branches") or []
    turns = br[0].get("prior_turns") if br and br[0].get("prior_turns") else []
    if not turns:
        return "\u2014 no prior turns \u2014"
    return "\n".join(f"{t.get('speaker', '?')}:  {t.get('text', '')}" for t in turns)


def fmt_branches(dlg):
    out = []
    for i, b in enumerate(dlg.get("branches") or [], 1):
        out.append(f"\u25b8 b{i}")
        out.append(f"    reply:  {b.get('reply', '')}")
        out.append(f"    final:  {b.get('final_answer', '')}")
        out.append("")
    return "\n".join(out).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=REPO_ROOT)
    ap.add_argument("--out", default=os.path.join(PHASE, "data", "task_setup"))
    ap.add_argument("--id-file", required=True)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--stories", type=int, default=None)
    ap.add_argument("--max-tasks", type=int, default=None)
    a = ap.parse_args()

    ids = load_ids(a.id_file)
    sel = ids[a.skip :]
    if a.stories is not None:
        sel = sel[: a.stories]
    print(f"{len(ids)} ids in file; using {len(sel)} (skipped {a.skip})")

    sdir = os.path.join(a.root, "outputs", "stories")
    cdir = os.path.join(a.root, "outputs", "collapsed_datasets")
    tasks = []
    for sid in sel:
        if a.max_tasks and len(tasks) >= a.max_tasks:
            break
        cpath = os.path.join(cdir, f"collapsed_dataset_{sid}.json")
        if not os.path.exists(cpath):
            print(f"  ! missing collapsed file: {cpath}")
            continue
        story = read_story(sdir, sid)
        for n, dlg in enumerate(load_dialogues(cpath)):
            if a.max_tasks and len(tasks) >= a.max_tasks:
                break
            tasks.append(
                {
                    "data": {
                        "sample_id": f"{sid}__{dlg.get('target_relation', 'REL')}__{n}",
                        "story_id": sid,
                        "relation": dlg.get("target_relation", ""),
                        "story": story,
                        "priors": fmt_priors(dlg),
                        "query": " ".join(
                            (dlg.get("ambiguous_user_question", "")).split()
                        ),
                        "clarification": " ".join(
                            (dlg.get("clarification_question", "")).split()
                        ),
                        "branches": fmt_branches(dlg),
                    }
                }
            )

    out = os.path.join(a.out, "tasks.json")
    json.dump(tasks, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"wrote {len(tasks)} tasks -> {os.path.abspath(out)} (cap {a.max_tasks})")


if __name__ == "__main__":
    main()
