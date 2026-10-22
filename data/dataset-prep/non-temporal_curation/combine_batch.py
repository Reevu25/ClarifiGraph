"""Combine an annotated batch's NON-temporal stories for the KG pipeline. Run AFTER annotation.

For batch N it takes that batch's newly-added rows in each annotator file (boundaries from
batches.json), keeps only the NON-temporal (' : no') stories, stacks them in ANNOTATOR order, and:
  * writes the per-batch CURRENT file (fed to the pipeline for THIS batch only) ->
        story_ids_batch_combined_no_current_<N>.txt   (plain ids)
  * APPENDS that same block to the growing MAIN merged file (the running record) ->
        story_ids_batch_combined_no.txt
  * records the batch in batches.json 'combined_into_main'.

So each pipeline run generates datasets for ONLY the new stories, while main keeps the full history.

Guards: the batch's rows must be fully annotated (' : yes/no'); a batch can't be combined twice.

Run:  python combine_batch.py [--batch N]     (default: the earliest not-yet-combined batch)
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BATCHES = ROOT / "batches.json"


def read_lines(path):
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _marker(line):
    parts = line.split(":", 1)
    return parts[1].strip().lower() if len(parts) == 2 else ""


def story_id(line):
    return line.split(":")[0].strip()


def main():
    cfg = json.loads(BATCHES.read_text(encoding="utf-8"))
    sizes = cfg["per_annotator_sizes"]                 # index i -> batch i+1
    order = cfg["annotator_order"]                     # e.g. ["reevu", "subham"]
    files = {who: ROOT / fn for who, fn in cfg["annotator_files"].items()}
    main_file = ROOT / cfg["main_merged"]
    done = set(cfg.get("combined_into_main", []))

    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=None)
    batch = ap.parse_args().batch
    if batch is None:
        pending = [i + 1 for i in range(len(sizes)) if (i + 1) not in done]
        if not pending:
            raise SystemExit("Nothing to combine: every batch is already merged into main.")
        batch = pending[0]
    if batch in done:
        raise SystemExit(f"ABORT: batch {batch} is already combined into main.")
    if not (1 <= batch <= len(sizes)):
        raise SystemExit(f"ABORT: batch {batch} is not defined in batches.json (have {len(sizes)}).")

    start = sum(sizes[:batch - 1])
    end = start + sizes[batch - 1]

    block = []                                          # non-temporal ids, stacked in `order`
    for who in order:
        lines = read_lines(files[who])
        if len(lines) < end:
            raise SystemExit(f"ABORT: {files[who].name} has {len(lines)} rows; "
                             f"batch {batch} needs at least {end}.")
        rows = lines[start:end]
        unmarked = [r for r in rows if _marker(r) not in ("yes", "no")]
        if unmarked:
            raise SystemExit(f"ABORT: {len(unmarked)} of {who}'s batch-{batch} rows are not annotated "
                             f"' : yes/no' (e.g. {unmarked[0]!r}). Finish marking before combining.")
        block += [story_id(r) for r in rows if _marker(r) == "no"]

    current = ROOT / f"story_ids_batch_combined_no_current_{batch}.txt"
    current.write_text("\n".join(block) + "\n", encoding="utf-8")

    data = main_file.read_bytes()                       # append to main (trailing-newline safe)
    with main_file.open("a", encoding="utf-8") as fh:
        if data and not data.endswith(b"\n"):
            fh.write("\n")
        fh.writelines(s + "\n" for s in block)

    cfg["combined_into_main"] = sorted(done | {batch})
    BATCHES.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    kept_by = {who: 0 for who in order}
    # (recompute per-annotator kept counts for the print, in order)
    for who in order:
        rows = read_lines(files[who])[start:end]
        kept_by[who] = sum(1 for r in rows if _marker(r) == "no")
    print(f"batch {batch}: rows [{start}:{end}] per annotator | non-temporal kept: "
          + ", ".join(f"{who}={kept_by[who]}" for who in order) + f" -> {len(block)} total")
    print(f"wrote CURRENT -> {current.name} ({len(block)} ids)  [feed this to the KG pipeline]")
    print(f"appended {len(block)} -> {main_file.name} (now {len(read_lines(main_file))} ids)")
    print(f"order = {order}")


if __name__ == "__main__":
    main()
