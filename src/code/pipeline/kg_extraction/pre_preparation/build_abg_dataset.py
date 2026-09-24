"""
Build a pipeline-ready stories file from the raw Abg-CoQA training data.

Reproduces the filtering the notebook does inline before running the pipeline:
  1. Load coqa_abg_train.json (a {"version", "data": [...]} dict).
  2. Keep only rows where ambiguity == "ambiguous".
  3. Deduplicate to one row per story by the id prefix (text before the first '|').
  4. Emit {"story_id": <prefix>, "story": <story text>}.

Output: src/data/interim/coqa_abg_ambiguous_stories.json — a single JSON array, ready for:
    python src/code/pipeline/kg_extraction/run.py --input src/data/interim/coqa_abg_ambiguous_stories.json ...

Run from the repo root (both INPUT_PATH/OUTPUT_PATH below are repo-root-relative):
    python src/code/pipeline/kg_extraction/pre_preparation/build_abg_dataset.py

`story_id` / `story` are read unchanged by oie_pipeline.io_utils.load_stories
(they're in ID_FIELDS / STORY_FIELDS), so no pipeline change is needed.
"""

import json

INPUT_PATH = "src/data/external/coqa_abg_train.json"
OUTPUT_PATH = "src/data/interim/coqa_abg_ambiguous_stories.json"


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # Handle {"data": [...]} wrapping, a bare list, or any single-value dict.
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        items = raw.get("data", next(iter(raw.values())))
    else:
        raise ValueError(f"Unexpected JSON structure in {INPUT_PATH}: {type(raw).__name__}")

    ambiguous = [it for it in items if it.get("ambiguity") == "ambiguous"]
    print(f"Ambiguous rows           : {len(ambiguous)}")

    seen = set()
    unique_stories = []
    for it in ambiguous:
        prefix = it["id"].split("|")[0]
        if prefix not in seen:
            seen.add(prefix)
            unique_stories.append({"story_id": prefix, "story": it["story"]})

    print(f"Unique ambiguous stories : {len(unique_stories)}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(unique_stories, f, indent=2, ensure_ascii=False)

    print(f"Wrote                    : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
