# evaluation/

How we judged the pipeline's output. Separate from the pipeline: nothing in `src/` depends on it.

| Folder | What it is |
|---|---|
| `README.md` | This file. |
| `phase1/` | Quality of the generated dialogues: two human annotators and an LLM judge rate a sample on a rubric, and we measure how much they agree. |
| `phase2/` | Usefulness of the generated dialogues: a ModernBERT ambiguity detector trained on them vs. on real Abg-CoQA, tested on real Abg-CoQA. |
