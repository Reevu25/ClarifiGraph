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
| `data/task_setup/rubric.docx` | **The rubric.** Definitions of every criterion, what each value means, and worked examples. Read this first. |
| `data/task_setup/rubric_examples.docx` | **Full examples.** All worked samples in full (story, query, clarification, branches, labels). The rubric points here by `#index`. |
| `data/task_setup/label_config.xml` | The Label Studio interface (the screen you'll label on). You paste this into the project once. |
| `data/task_setup/tasks.json` | The dialogues to label, already prepared. You import this into the project. |
| `data/dataset-prep/non-temporal_curation/kept_ids.txt` (repo root) | The list of story IDs this batch was built from. Reference only — you don't open it to label. |
| `code/task_setup/build_tasks.py` | The script that produced `tasks.json`. Only needed if the batch must be regenerated (see §5). |

---

## 2. How to read the rubric (do this before labeling)

Open **`rubric.docx`** and read in this order:

1. **"How to read the examples"** and **"How this rubric is organized"** — these explain the
   five categories and how grouped criteria (like C1a/C1b) work. ~5 minutes.
2. **"NA & dependency cheat-sheet"** — one table showing, for every criterion, when to answer
   it and when to mark **NA**. Keep this page open while labeling.
3. **Each criterion A1 → E1b** — definition, the value options, the NA rule, and examples.

**Using the examples.** Every example in the rubric starts with a locator line like
`#7 · UNDERGO · Minh Pham · id 37trt2x24qr5`. The quoted query and the verdict are usually
enough. When you want the *whole* dialogue for that case, open
**`rubric_examples.docx`** and find the card with the same `#index` — it has the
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
paste the entire contents of **`label_config.xml`**, and **Save**. The preview on the right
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
values and the Notes). Save it as `data/human_annotation/<your-name>-labels.json`, the format the
agreement scripts read (see §7).

---

## 5. Regenerating tasks (only if needed)

`tasks.json` is already built, so normally you skip this. To rebuild from raw data:

From the repo root:
```
python evaluation/phase1/code/task_setup/build_tasks.py \
  --id-file data/dataset-prep/non-temporal_curation/kept_ids.txt \
  --skip 20 --stories 25 --max-tasks 50
```

`--root` is the folder containing `outputs/` (default: the repo root). `--skip`/`--stories` select
which story IDs (by order in the id-file); `--max-tasks` caps the total. It writes
`evaluation/phase1/data/task_setup/tasks.json` (change with `--out`).

It needs a pipeline run first: it reads `outputs/stories/` and `outputs/collapsed_datasets/`,
which are not in the repo. Rebuilding from a newer run gives different dialogues from the
committed `tasks.json`, so the existing labels would no longer match.

---

## 6. Quick reference — criteria and the key gates

The meanings below are the same short notes as in the labelling interface (`label_config.xml`).
Full definitions, with worked examples, are in `rubric.docx`.

**A — Setup.** Judge on **story + priors + query** only; ignore the clarification here.

| Code | Question | Values |
|---|---|---|
| **A1** | Type of the initial query | `unambiguous` = one reading · `ambiguous` = several readings you can **list** (pick from a menu) · `vague` = underspecified, can't list the readings |
| **A2** | Do the prior turns already resolve it? | `yes` = the priors pin the referent, so it is answerable without clarifying · `no` = they don't (**no priors also = `no`**). Never NA. |

**B — Decision.**

| Code | Question | Values |
|---|---|---|
| **B1** | Right action: clarify or answer? | `correct` · `over-clarified` = answerable, but clarified anyway · `under-clarified` = ambiguous or vague, but answered directly. Incomplete options are **not** under-clarified (that is C1b). |

**C — Clarification quality.** Only when a clarification is present (otherwise NA).

| Code | Question | Values |
|---|---|---|
| **C1a** | Aim: does it target the genuine ambiguity? | `yes` = points at the real source of confusion · `no` = resolves a different or invented ambiguity, or forces a vague question into a fake choice. NA also when B1 = over-clarified. |
| **C1b** | Coverage: do the options cover the genuine readings? | `yes` = none missing, none spurious · `no` = a real reading is missing, or a spurious option is added. NA also when B1 = over-clarified. |
| **C2** | Distinctness: can each option give a genuinely different answer? | `yes` · `no` = options collapse: synonyms, process vs person, one entity under two descriptions, announcement vs happening. |
| **C3** | No answer leakage? | `yes` = no option spells out a branch's final answer · `no` = an option states the answer outright. |
| **C4** | Multi-hop coherence | Only for 2+ clarifications in a chain; NA for a single clarification (the usual case). |

**D — Resolution.** The branches.

| Code | Question | Values |
|---|---|---|
| **D1** | Does each final answer the chosen reading? | `all-match` · `some-mismatch` = at least one branch answers a different reading (broadened option, wrong person, announcement vs happening). |
| **D2** | Distinct outcomes (fake-ambiguity check)? | `yes` = the branch finals are substantively different, so the choice mattered · `no` = they say essentially the same thing. |
| **D3** | Is each final complete? | `adequate` = a complete, correct answer to its reading · `inadequate` = thin, evasive, or answers the wrong unit. |

**E — Grounding.**

| Code | Question | Values |
|---|---|---|
| **E1a** | Are the finals faithful to the story? | `yes` = every final is supported by the story · `no` = a final states something the story doesn't back up. |
| **E1b** | Hallucination anywhere, including wrong-time facts? | `none` = every claim traces to the story · `present` = some turn asserts an unsupported fact: an invented entity, or a real fact placed at the wrong time. Never NA. |

**Gates to remember:**
- **B1 = over-clarified → set C1a and C1b to NA** (the red note under Section C reminds you).
  C2 and C3 are still judged.
- **C4 = NA** unless there are two or more clarifications in a chain (almost always NA).
- **A1, A2, E1b** are never NA.
- **NA means structurally absent**, not "unsure". Every dialogue in `tasks.json` has a
  clarification, so C2 and C3 are never NA there, and B1 is never `under-clarified`.

When in doubt, the cheat-sheet table in `rubric.docx` is the fastest answer.

---

## 7. After labelling

From `evaluation/phase1/`, compare two annotators' exports (default: reevu vs subham):

```
python code/human_annotation/agreement.py [labels_A.json labels_B.json out.csv]   # raw agreement + Cohen's κ per criterion
python code/human_annotation/compare_two.py                                       # side-by-side HTML viewer
```

The current results and what they mean: [`../human_annotation/Results.md`](../human_annotation/Results.md).
