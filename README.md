# ClarifiGraph

Generates multi-turn **ambiguity-clarification dialogues** from stories, using a knowledge graph
to find what is ambiguous — and evaluates how good and how useful those dialogues are.

## The problem

In conversational question answering, a user's question is sometimes ambiguous: it fits more than
one person or thing in the story. A good assistant should notice this and ask which one is meant,
instead of guessing. To train and test that behaviour you need dialogues that contain such
clarifications. The human-annotated dataset for this, Abg-CoQA, is small, and making more by hand
is slow and costly.

## The approach

ClarifiGraph builds these dialogues automatically from CoQA stories, in two stages:

1. **KG extraction** — an LLM turns each story into a knowledge graph of
   (subject, relation, object) triples.
2. **Dialogue generation** — a relation that several different entities share in the graph is a
   candidate ambiguity (two people both *worked as* something: "What did he work as?"). For each
   one, the pipeline builds a clarification tree, has an LLM write the dialogue, rewrites it to
   sound natural, and drops ambiguities that turn out to be false.

The ambiguity comes from the graph, not from human annotation, so the output scales with the
number of stories you run.

> **TODO:** explain non-temporal filtering — why stories whose ambiguity is about time ("before or
> after event E") are dropped before the pipeline, and how humans marked them. The steps are in
> `data/dataset-prep/README.md`.

## How we evaluate it

- **Phase 1 — quality.** Two humans and an LLM judge rate a sample of generated dialogues on a
  rubric; we measure how much they agree.
- **Phase 2 — usefulness.** A ModernBERT ambiguity detector is trained on our dialogues and,
  separately, on real Abg-CoQA dialogues; both are tested on real Abg-CoQA.

## Repository map

**Every folder has a `README.md` that lists everything in that folder and what it is.** When you
open a folder, read its README first.

```
src/                     pipeline code
  kg_extraction/           Stage 1: story -> knowledge graph
  dialogue_generation/     Stage 2: knowledge graph -> clarification dialogues
docs/                    pipeline docs (start with overview.md)
data/                    pipeline input
  external/                downloaded datasets (not committed)
  dataset-prep/            how our input stories were built and curated
evaluation/              judging the pipeline's output
  phase1/                  quality: human + LLM-judge rating
  phase2/                  usefulness: ModernBERT ambiguity detection
```

## Setup

1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` (repo root) and fill in the keys for the stages you run — Stage 1
   needs `OPENROUTER_API_KEY` + the Neo4j credentials; Stage 2 needs `GEMINI_API_KEY` /
   `GROQ_API_KEY` (OpenRouter is its last fallback).
3. Download the datasets into `data/external/` — see `data/external/README.md`.
4. Build the input stories file: `python data/dataset-prep/dataset-builder/build_ambiguous_stories.py`
   (or try the pipeline first on `data/example_stories.json`).

## Running the pipeline

One command runs both stages:

```bash
python src/run_pipeline.py --input data/example_stories.json    # try it on 3 example stories
```

Output goes to `outputs/` at the repo root; the final dialogues are in
`outputs/collapsed_datasets/`. All run options, examples and notes: **`docs/overview.md`**.
