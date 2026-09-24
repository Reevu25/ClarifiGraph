"""Select the next scaling batch of ambiguous stories for manual temporality annotation.

Source pool: coqa_abg_ambiguous_stories.json  — 628 KG-filtered ambiguous stories
(list of {story_id, story}; lives at the repo root on the KG_Gen branch).

Workflow (append-in-place; we maintain ONE growing file per annotator, and repeat this each batch):
  1. Guard: EVERY existing id in both files must already be annotated ' : yes' / ' : no'.
     (Stops you stacking a new batch on an un-annotated one, and stops accidental double-runs.)
  2. Exclude every id already present in the two files (any count).
  3. From the remaining stories (kept in source order), shuffle with SEED and take 2*N_PER.
  4. Split: first N_PER -> Subham, next N_PER -> Reevu.
  5. APPEND the plain story_ids (one per line, no marker yet) BELOW the existing lines in the SAME
     files -- Subham -> story_ids_batch_subham.txt, Reevu -> story_ids_batch_reevu.txt
     (the *correct* reevu file: more 'yes' than story_ids_batch_reevu_annotated.txt).

The annotator then appends ' : yes' (temporal ambiguity) / ' : no' (not) to each new line; only
NON-temporal (' : no') stories are later combined and fed to the KG pipeline.

Fully reproducible from SEED. Run once per batch:  python scaling_select_batch.py
"""

import json
import random
import subprocess
from pathlib import Path

SEED = 42
N_PER = 100                       # per annotator -> 2*N_PER selected this batch

ROOT = Path(__file__).resolve().parent
SUBHAM = ROOT / "story_ids_batch_subham.txt"
REEVU = ROOT / "story_ids_batch_reevu.txt"          # the correct reevu file (more 'yes')
SOURCE = ROOT / "coqa_abg_ambiguous_stories.json"


def load_source_ids():
    # look beside this script, then at the repo root (KG_Gen keeps it at root), then the branch
    for cand in (SOURCE, ROOT.parent / "coqa_abg_ambiguous_stories.json"):
        if cand.exists():
            return [d["story_id"] for d in json.loads(cand.read_bytes().decode("utf-8"))]
    raw = subprocess.run(["git", "show", "KG_Gen:coqa_abg_ambiguous_stories.json"],
                         capture_output=True, cwd=ROOT).stdout
    return [d["story_id"] for d in json.loads(raw.decode("utf-8"))]


def read_lines(path):
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def is_marked(line):                                 # 'id : yes' / 'id : no' -> True
    parts = line.split(":", 1)
    return len(parts) == 2 and parts[1].strip().lower() in ("yes", "no")


def story_id(line):                                  # 'id : yes/no' or plain 'id' -> id
    return line.split(":")[0].strip()


def append_ids(path, ids):
    data = path.read_bytes()
    with path.open("a", encoding="utf-8") as fh:
        if data and not data.endswith(b"\n"):        # avoid gluing onto a no-trailing-newline last line
            fh.write("\n")
        fh.writelines(s + "\n" for s in ids)


def main():
    src = load_source_ids()
    sub_lines, rv_lines = read_lines(SUBHAM), read_lines(REEVU)

    unmarked = [ln for ln in sub_lines + rv_lines if not is_marked(ln)]
    if unmarked:
        raise SystemExit(
            f"ABORT: {len(unmarked)} existing id(s) are not yet annotated ' : yes/no' "
            f"(e.g. {unmarked[0]!r}). Finish marking the current batch before selecting the next.")

    excluded = {story_id(ln) for ln in sub_lines + rv_lines}
    remaining = [s for s in src if s not in excluded]         # source order, minus processed
    if len(remaining) < 2 * N_PER:
        raise SystemExit(f"ABORT: only {len(remaining)} stories remain; need {2*N_PER}.")

    order = list(remaining)
    random.seed(SEED)
    random.shuffle(order)
    picked = order[:2 * N_PER]
    subham_next, reevu_next = picked[:N_PER], picked[N_PER:2 * N_PER]

    assert len(set(picked)) == 2 * N_PER, "duplicate ids picked"
    assert not (set(picked) & excluded), "picked ids overlap already-annotated"

    append_ids(SUBHAM, subham_next)
    append_ids(REEVU, reevu_next)

    print(f"source={len(src)}  already-annotated={len(excluded)}  remaining pool={len(remaining)}")
    print(f"seed={SEED}: appended {N_PER} -> {SUBHAM.name} (now {len(sub_lines)+N_PER} lines) and "
          f"{N_PER} -> {REEVU.name} (now {len(rv_lines)+N_PER} lines)")
    print("subham next first 3:", subham_next[:3])
    print("reevu  next first 3:", reevu_next[:3])


if __name__ == "__main__":
    main()
