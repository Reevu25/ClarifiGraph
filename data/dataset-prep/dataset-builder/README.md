# data/dataset-prep/dataset-builder/

Builds the pipeline's default input file from the Abg-CoQA training set.

| File | What it is |
|---|---|
| `README.md` | This file. |
| `build_ambiguous_stories.py` | Reads `../../external/coqa_abg_train.json`, keeps the 741 rows marked `ambiguous`, keeps one row per story, and writes the 628 unique stories as `coqa_abg_ambiguous_stories.json` here. |
| `coqa_abg_ambiguous_stories.json` | The output. **Not committed** (CoQA text) — build it with the command below. Default `--input` of `src/run_pipeline.py`. Same format as `data/example_stories.json`. |

Run (from anywhere):

```
python data/dataset-prep/dataset-builder/build_ambiguous_stories.py
```
