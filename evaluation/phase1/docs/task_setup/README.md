# Clarification-Dialogue Labeling — Labeler Guide (README)

You will read short dialogues and mark each one against a set of criteria (A–E) describing
whether a question was ambiguous, whether the assistant clarified well, and whether the
answers were correct. This file tells you what each file is, how to read the rubric, how to
install the tool, and the exact steps to label.

---

## 1. The files

Paths are relative to `evaluation/phase1/` unless they start at the repo root.

| File | What it is |
|---|---|
| `data/task_setup/rubric_guide_v2.docx` | **The rubric.** Definitions of every criterion, what each value means, and worked examples. Read this first. |
| `data/task_setup/rubric_examples_companion.docx` | **Full examples.** All worked samples in full (story, query, clarification, branches, labels). The rubric points here by `#index`. |
| `data/task_setup/label_config_v2.xml` | The Label Studio interface (the screen you'll label on). You paste this into the project once. |
| `data/task_setup/tasks.json` | The dialogues to label, already prepared. You import this into the project. |
| `data/dataset-prep/non-temporal_curation/story_ids_batch_combined_no.txt` (repo root) | The list of story IDs this batch was built from. Reference only — you don't open it to label. |
| `code/task_setup/build_tasks_v2.py` | The script that produced `tasks.json`. Only needed if the batch must be regenerated (see §5). |

---

## 2. How to read the rubric (do this before labeling)

Open **`rubric_guide_v2.docx`** and read in this order:

1. **"How to read the examples"** and **"How this rubric is organized"** — these explain the
   five categories and how grouped criteria (like C1a/C1b) work. ~5 minutes.
2. **"NA & dependency cheat-sheet"** — one table showing, for every criterion, when to answer
   it and when to mark **NA**. Keep this page open while labeling.
3. **Each criterion A1 → E1b** — definition, the value options, the NA rule, and examples.

**Using the examples.** Every example in the rubric starts with a locator line like
`#7 · UNDERGO · Minh Pham · id 37trt2x24qr5`. The quoted query and the verdict are usually
enough. When you want the *whole* dialogue for that case, open
**`rubric_examples_companion.docx`** and find the card with the same `#index` — it has the
story, priors, query, clarification, branches, and the labels in full.

**The three habits the rubric asks for:**
- *Mark, don't agonize.* If two values both seem right, pick one and write why in Notes.
- *NA means structurally absent* (no clarification / no branches / single clarification), not
  "I'm unsure." If something is present but hard, make a call and note it.
- *Judge A1 blind* — decide the query's type from the story + priors + query only, before
  considering the clarification.

---

## 3. Install Label Studio (once)

In a terminal:

```
pip install label-studio
label-studio start
```

Open **http://localhost:8080**. On first run, create a local account — any email works
(e.g. `a@a.com`), nothing is sent anywhere; it's all on your machine.

---

## 4. Set up and label

**A. Create the project.** Click **Create Project**, name it (e.g. `ambiguity-v2`), continue
to the labeling setup (don't import yet).

**B. Paste the interface.** In **Labeling Setup → Custom template** (code view), clear the box,
paste the entire contents of **`label_config_v2.xml`**, and **Save**. The preview on the right
should show colored panels (story / priors / query / clarification / branches) and the A–E
criteria sections.

**C. Import the tasks.** Open **Import**, upload **`tasks.json`**, confirm the task count, and
**Save**.

**D. Label.** Open the project → **Label All Tasks**. For each task:
1. Read the five dialogue panels. The story ID is shown at the top.
2. Click **one value per criterion** down sections A–E. Click the **ⓘ "what to pick"** under a
   question if you need its short note.
3. Apply the gates as you go (see §6).
4. Write in the **Notes** box whenever a value was hard, surprising, or has no good fit — these
   notes are the real output.
5. Click **Submit** to move to the next task.

**E. Export when finished.** Project menu → **Export → JSON** (full JSON, so it keeps both the
values and the Notes). Save that file and send it back for analysis.

---

## 5. Regenerating tasks (only if needed)

`tasks.json` is already built, so normally you skip this. To rebuild from raw data:

From the repo root:
```
python evaluation/phase1/code/task_setup/build_tasks_v2.py \
  --id-file data/dataset-prep/non-temporal_curation/story_ids_batch_combined_no.txt \
  --skip 20 --stories 25 --max-tasks 50
```

`--root` is the folder containing `outputs/` (default: the repo root). `--skip`/`--stories` select
which story IDs (by order in the id-file); `--max-tasks` caps the total. It writes
`evaluation/phase1/data/task_setup/tasks.json` (change with `--out`).

---

## 6. Quick reference — criteria and the key gates

Judged on **story + priors + query** (ignore the clarification here):
- **A1** type — `unambiguous / ambiguous / vague`  (ambiguous = readings you can LIST; vague = can't list)
- **A2** priors already resolve it? — `yes / no`  (no priors = `no`)

The decision:
- **B1** right action — `correct / over-clarified / under-clarified`

Clarification quality (only if a clarification is present):
- **C1a** aim — `yes / no / NA`  ·  **C1b** coverage — `yes / no / NA`
- **C2** options distinct? — `yes / no / NA`
- **C3** no answer-leakage? — `yes / no / NA`
- **C4** multi-hop coherence — `yes / no / NA`

The branches:
- **D1** final matches the choice? — `all-match / some-mismatch / NA`
- **D2** branch answers genuinely differ? — `yes / no / NA`  (no = fake ambiguity)
- **D3** each final complete? — `adequate / inadequate / NA`

Grounding:
- **E1a** finals faithful to story? — `yes / no / NA`
- **E1b** hallucination anywhere (incl. wrong-time facts)? — `none / present`

**Gates to remember:**
- **B1 = over-clarified → set C1a and C1b to NA** (the red note under Section C reminds you).
- **C4 = NA** unless there are two or more clarifications in a chain (almost always NA).
- **A1, A2, E1b** are never NA.

When in doubt, the cheat-sheet table in `rubric_guide_v2.docx` is the fastest answer.
