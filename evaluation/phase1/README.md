# evaluation/phase1/

Rating the generated dialogues. 50 dialogues were labelled on a rubric (criteria A1–E1b: is the
question ambiguous, was the clarification good, are the answers right) by two humans (R,
S) and by an LLM judge (Claude Opus 4.8). A second, balanced set of 100 checks whether the
judge can also recognise dialogues that are *not* ambiguous. The rubric is
`data/task_setup/rubric.docx`; the docs call it "rubric v2", its second version.

The work has four topics, in this order. Each topic has the same name in every folder where it has files:

| Topic | What it is |
|---|---|
| `task_setup` | Building the 50 Label Studio tasks, the rubric and the labelling interface. |
| `human_annotation` | The two humans' labels and their agreement (raw % and Cohen's κ per criterion). |
| `llm_judge` | The LLM judge's labels and its agreement with each human. |
| `balanced_recheck` | 50 ambiguous + 50 unambiguous dialogues, to test whether the judge recognises non-ambiguity. |

| Folder | What it holds |
|---|---|
| `README.md` | This file. |
| `code/` | Scripts that build the tasks and compute agreement. Every script finds its files from its own location, so it runs from any folder. |
| `data/` | Inputs: tasks, rubric, interface, the humans' label exports. |
| `results/` | Outputs: agreement tables, side-by-side HTML viewers, the judge's labels. |
| `docs/` | Per-topic write-ups. Start with `docs/llm_judge/README.md`. |
