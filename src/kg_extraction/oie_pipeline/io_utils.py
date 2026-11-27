"""
Input loading + incremental output saving.

MINIMAL INPUT FORMAT
--------------------
Each input ROW = one independent story. The only REQUIRED field is the story text.
Supported files (auto-detected by extension):

    .jsonl  — one JSON object per line:   {"id": "story_001", "story": "..."}
    .json   — a JSON array of such objects, OR a {"data": [...]} / {id: story} mapping
    .csv    — columns including a `story` column (and optionally `id`)

`id` is optional here — if absent, the row index is used. But Stage 2 looks stories up in
CoQA by id, so for the full pipeline give each row its CoQA story id.

ADAPTING A DIFFERENT SCHEMA
---------------------------
The text may also be in `text`, `passage` or `context`, and the id in `story_id` or `_id`.
If your dataset uses other names, edit STORY_FIELDS / ID_FIELDS, marked `# >>> EDIT HERE` below.
That is the single place that maps your column names to {id, story}.
"""

import csv
import json
import os
import random


# Field names the loader looks for. Change these to match your dataset.
# >>> EDIT HERE to map your columns <<<
STORY_FIELDS = ("story", "text", "passage", "context")   # first one present wins
ID_FIELDS = ("id", "story_id", "_id")                    # first one present wins


def _normalize_row(row: dict, index: int) -> dict | None:
    """Map an arbitrary input row to {"id": str, "story": str}, or None to skip."""
    story = next((row[f] for f in STORY_FIELDS if f in row and row[f]), None)
    if story is None:
        return None  # no story text -> skip this row
    sid = next((row[f] for f in ID_FIELDS if f in row and row[f] not in (None, "")), None)
    return {"id": str(sid) if sid is not None else str(index), "story": str(story)}


def load_stories(path: str) -> list[dict]:
    """Load `path` (.jsonl/.json/.csv) into a list of {"id", "story"} dicts."""
    ext = os.path.splitext(path)[1].lower()

    if ext == ".jsonl":
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

    elif ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, list):
            rows = raw
        elif isinstance(raw, dict) and "data" in raw:
            rows = raw["data"]
        elif isinstance(raw, dict):
            # {id: story_text} or {id: {..fields..}} mapping
            rows = []
            for k, v in raw.items():
                if isinstance(v, dict):
                    rows.append({"id": k, **v})
                else:
                    rows.append({"id": k, "story": v})
        else:
            raise ValueError(f"Unsupported JSON structure in {path}")

    elif ext == ".csv":
        with open(path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

    else:
        raise ValueError(f"Unsupported input extension '{ext}'. Use .jsonl, .json, or .csv")

    stories = []
    skipped = 0
    for i, row in enumerate(rows):
        norm = _normalize_row(row, i)
        if norm is None:
            skipped += 1
            continue
        stories.append(norm)

    print(f"📚 Loaded {len(stories)} stories from {path}" + (f" (skipped {skipped} with no story text)" if skipped else ""))
    return stories


def select_stories(stories: list[dict], ids_file: str | None = None,
                   limit: int | None = None, seed: int = 42) -> list[dict]:
    """
    Choose which stories to process:

    1. If `ids_file` is given AND exists -> process exactly the ids listed in it
       (one story id per line), in file order. Ids not found in the dataset are
       reported and skipped. Then capped to the first `limit` if `limit` is set.
    2. Otherwise -> RANDOM SAMPLE:
         - if `limit` is None or `limit >= len(stories)` -> use the WHOLE dataset
         - else -> randomly sample `limit` stories (deterministic via `seed`,
           so resuming a run picks the same subset).

    Selection is deterministic in both branches, which is what makes --resume safe.
    """
    # ── Branch 1: explicit id list ──────────────────────────────────────────
    if ids_file and os.path.exists(ids_file):
        with open(ids_file, "r", encoding="utf-8") as f:
            wanted = [line.strip() for line in f if line.strip()]
        lookup = {s["id"]: s for s in stories}
        selected, missing = [], []
        for sid in wanted:
            if sid in lookup:
                selected.append(lookup[sid])
            else:
                missing.append(sid)
        print(f"🗂  ID file '{ids_file}': {len(wanted)} ids requested, "
              f"{len(selected)} matched" + (f", {len(missing)} not in dataset" if missing else ""))
        if missing:
            print(f"   ⚠️ Missing: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
        if limit is not None and limit < len(selected):
            selected = selected[:limit]
            print(f"🔢 Capped to first {limit} matched stories.")
        return selected

    # ── Branch 2: random sampling (no id file / file not found) ─────────────
    if ids_file:
        print(f"⚠️ ID file '{ids_file}' not found — falling back to random sampling.")
    if limit is None or limit >= len(stories):
        print(f"🎲 No sampling: using all {len(stories)} stories "
              f"(limit {'unset' if limit is None else f'{limit} >= dataset size'}).")
        return stories
    random.seed(seed)
    sample = random.sample(stories, limit)
    print(f"🎲 Randomly sampled {limit} of {len(stories)} stories (seed={seed}).")
    return sample


def load_existing(output_path: str) -> dict:
    """Resume support: load prior results and drop failed records so they retry."""
    if not os.path.exists(output_path):
        return {}
    with open(output_path, "r", encoding="utf-8") as f:
        results = json.load(f)
    failed = [k for k, v in results.items() if isinstance(v, dict) and v.get("error") is not None]
    for k in failed:
        del results[k]
    print(f"🔄 Resuming: {len(results)} valid records found, {len(failed)} failed records will retry.")
    return results


def save_incremental(output_path: str, results: dict) -> None:
    """Write the full results dict (called after every story)."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
