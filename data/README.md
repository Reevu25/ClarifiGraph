# data/

Input for the pipeline: the datasets it starts from, and how we picked the stories we ran it on.
Only small files are committed. CoQA story text is downloaded or rebuilt locally, never committed
(the example files hold 3 stories, for format only).

| File / folder | What it is |
|---|---|
| `README.md` | This file. |
| `example_input_stories.json` | 3 real stories in the format Stage 1 reads: a list of `{"story_id", "story"}`. Try the pipeline with `python src/run_pipeline.py --input data/example_input_stories.json`. |
| `example_ids_file.txt` | 2 of those story ids, one per line — the format of Stage 1's `--ids-file`, which limits a run to the listed stories. |
| `external/` | Datasets downloaded from their source (CoQA, Abg-CoQA). Not committed — its README says where to get each file. |
| `dataset-prep/` | How our real input was made: the 628-story file built from Abg-CoQA, and the human curation of which stories to use. |
