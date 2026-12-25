<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wordmark-dark.svg">
  <img alt="ClarifiGraph" src="docs/assets/wordmark-light.svg" width="420">
</picture>

### Ask, don't guess: clarification dialogues generated from knowledge graphs

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](requirements.txt)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-dataset-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/datasets/Gabbar365/ClarifiGraph)
[![Docs](https://img.shields.io/badge/docs-pipeline%20overview-informational.svg)](docs/overview.md)

</div>

<a href="docs/assets/pipeline.svg"><img alt="The ClarifiGraph pipeline. Stage 1 turns a story into a knowledge graph; Stage 2 finds ambiguity in the graph without an LLM, then uses an LLM to write, polish and check the clarification dialogue." src="docs/assets/pipeline.svg" width="100%"></a>

A good assistant knows when **not** to answer. Ask *"What job did one of the co-creators have?"*
about a story with three co-creators, and the right reply is a question: *"Which one: Fred
Barton, Hubert Joseph Schlafly or Irving Kahn?"* Training and testing that behaviour needs dialogues
that contain such clarifications, and the human-annotated ones are scarce.

**ClarifiGraph generates them automatically.** It turns each story into a **knowledge graph**
and finds ambiguity in its *structure*: when one relation (say `WORKED_AS`) belongs to several
different entities, a question about that relation cannot be answered without asking which
entity is meant. The graph decides **what** is ambiguous and **which answers compete**; an LLM
only writes the words, and its output is checked against the story at every step. The result
is multi-turn dialogues in the same shape as the human-annotated
[Abg-CoQA](https://github.com/MeiqiGuo/AKBC2021-Abg-CoQA) benchmark, at the scale of however many
stories you run.

## Contents

- [Why ClarifiGraph](#why-clarifigraph)
- [How it works](#how-it-works)
- [Example output](#example-output)
- [Evaluation and results](#evaluation-and-results)
- [Scope and limitations](#scope-and-limitations)
- [Repository map](#repository-map)
- [Setup](#setup)
- [Running the pipeline](#running-the-pipeline)
- [Reproducing the evaluation](#reproducing-the-evaluation)
- [Citation](#citation) · [Contributing](#contributing) · [License](#license) · [Acknowledgements](#acknowledgements)

## Why ClarifiGraph

**The problem.** In conversational question answering, a user's question is sometimes
ambiguous: it fits more than one person or thing in the passage. Benchmarks like CoQA and QuAC
assume every question has one answer. [Abg-CoQA](https://github.com/MeiqiGuo/AKBC2021-Abg-CoQA)
adds the missing case: given a story and the conversation so far, decide whether the next
question is ambiguous and, if it is, ask a clarifying question. It is carefully hand-annotated,
and therefore small (994 ambiguous questions out of 8,615 across 3,968 passages).

**Why not just ask an LLM to write more?** Because nothing makes the ambiguity real. An LLM asked
to invent an ambiguous question tends to write one that is merely *vague*, lists options that do
not actually compete in the story, or gives branches that end in the same answer. That is noise a
model trained on the data cannot tell apart from signal.

**Our idea.** The information an LLM lacks, *which things actually compete for this question*, is
already in the structure of a per-story knowledge graph. So we split the work:

| | Decided by | How |
|---|---|---|
| Which questions are ambiguous | **The graph** | a relation with two or more different source entities |
| Which options compete, and each one's answer | **The graph** | the walk from those entities to their answers |
| The words: question, clarification, replies, answers | **The LLM** | prompted per turn, checked against the story |

**Problem statement.** Given a story *S* and its knowledge graph *G*, produce **clarification
trees** grounded in *S*:

- The root is a question *q* that is genuinely ambiguous given *S*.
- Each fork offers the options *O* = {o₁ … oₘ} (m ≥ 2) that actually compete at that point.
- Each option leads either to an answer *aᵢ* that is grounded in *S* and differs from its siblings'
  answers, or, when the graph needs another hop to reach the answer, to a **further
  clarification**: a nested fork. That nesting is **multi-hop** clarification.

Every path from the root to an answer becomes one natural **multi-turn** dialogue: the question,
one or more clarifications with the user's replies, then the answer, optionally preceded by *K*
ordinary turns, as in Abg-CoQA. The output should be **controllable** (the graph, not the LLM,
fixes what is ambiguous), **faithful** (every option and answer is supported by the story) and
**scalable** (no human in the loop).

## How it works

<a href="docs/assets/kg_to_dialogue.svg"><img alt="Left: a knowledge graph in which four people wrote documents; four coloured, numbered paths run from the question to each WROTE answer, two of them sharing the route Marsh, task force, Doyle. Right: the dialogue those paths become: one clarification at the start, a second one at Doyle, and one answer per path." src="docs/assets/kg_to_dialogue.svg" width="100%"></a>

*Each path through the graph from the question to an answer becomes one dialogue. Wherever paths
split, the assistant asks which one the user means; where two paths share a stretch of the graph,
it has to ask more than once.*

**Stage 1: story → knowledge graph** ([`src/kg_extraction`](src/kg_extraction), details in
[`docs/kg_extraction.md`](docs/kg_extraction.md)). One LLM, via OpenRouter, rewrites pronouns to
the entities they refer to, extracts (subject, relation, object) triples into Neo4j, and merges
duplicate entities ("Cathy" / "Cathy Smith") and synonym relations (`WORKS_AS` / `EMPLOYED_AS`).
The merging matters because Stage 2's Step 1 finds ambiguity by exact relation names:

- **An unmerged synonym hides a real ambiguity.** With Cathy `WORKS_AS` teacher and Mary
  `EMPLOYED_AS` nurse, each relation has a single entity, so "What does she do for a living?" is
  never flagged. Merged into one `WORKS_AS`, both people share the relation and it is caught.
- **An unmerged duplicate creates a false one.** Cathy `WORKS_AS` teacher and Cathy Smith
  `WORKS_AS` teacher look like two different people sharing a relation. Merged into one node,
  there is nothing left to ask.

**Stage 2: graph → clarification dialogues** ([`src/dialogue_generation`](src/dialogue_generation),
details in [`docs/dialogue_generation.md`](docs/dialogue_generation.md)).

| Step | What it does | LLM? |
|---|---|---|
| **1 · Find ambiguity** | Finds every relation with two or more different source entities and builds a *clarification tree*: from the closest common ancestor, it walks the graph and adds a "which one?" fork wherever more than one answer can still be reached. Each option is labelled with the entity that actually owns the answer. | no |
| **2a · Prior turns** | Writes *K* ordinary question–answer turns (default 2) that come before the ambiguous question, as in Abg-CoQA, from graph facts that name none of the competing entities. | yes |
| **2b · Write dialogue** | Writes the opening question (shown every branch's answer, so it fits all of them), the clarification (option names only, so it never gives an answer away), each user reply and each final answer. Drops relations whose branches all give the same answer. | yes |
| **3 · Make natural** | Rewrites the template-like turns into natural conversation without changing the tree. | yes |
| **4 · Check vs story** | Removes options that are wrong, duplicated, unsupported by the story or trivial; merges options that state the same fact; merges splits that only differ in granularity (a town vs a building in it). Drops relations left with one answer. | yes |

<details>
<summary><b>Three checks that keep prior turns from giving the answer away</b></summary>

Adding turns before the ambiguous question can quietly resolve it: if a prior turn talks about
one comedian, "the comedian" now has an obvious referent. Each check below can strip a relation's
prior turns, leaving the ambiguous question first in its dialogue (*K* = 0) rather than shipping a
fake ambiguity.

1. **Fact selection** (structural): prior turns come only from graph facts in which no competing
   entity appears, spread across different entities so no single one dominates the conversation.
2. **Name check** (structural): the written turns are scanned for any competing entity's name.
3. **Context judge** (LLM): reads the prior turns, the ambiguous question and the candidates, and
   decides whether the turns already point to one candidate, directly or by implication.

</details>

### Multi-turn and multi-hop clarification

A dialogue is **multi-turn** in two ways: *K* ordinary turns can come before the ambiguous
question (above), and resolving the ambiguity can itself take more than one clarification.

That second case is **multi-hop**. Step 1 walks the graph from the competing entities toward
their answers. When the walk reaches a node that is itself an answer *and* also leads on to
another answer through a different relation, the user gets a second "which one?". The relation
in between becomes a clarification turn of its own. In the figure above, Doyle wrote the Field
Notes and also supervises Hale, who wrote the Arrest Memo, so choosing "Doyle's side" leads to a
second clarification. That figure is the pipeline's tree for a story written to test multi-hop,
and the nested clarification survives every step, including Step 4. Whether a graph yields a nested
fork depends on its shape, not on the story's length: it needs a chain of relations, and repeating
the same relation (A wrote B wrote C) does not nest.

**Cyclic graphs.** Story graphs often contain cycles, where a naive walk keeps re-asking about
the same answers through unrelated relations. Two guards stop that: a path never revisits a node,
and on graphs with cycles at most three clarification turns are asked before the remaining
answers are given together. Neither guard changes anything on a graph without cycles.

## Example output

A real dialogue produced by the pipeline (Stage 2, *K* = 2) for a CoQA story about the invention
of the teleprompter. The two prior turns come from neutral graph facts, then the ambiguous turn,
the clarification, and one branch per co-worker:

```text
User:       In which country is Chicago?
Assistant:  Chicago is in the USA.
User:       What did the co-workers create?
Assistant:  They created the teleprompter.
User:       What job did one of the co-creators of the teleprompter have?      ← ambiguous
Assistant:  Which co-worker are you asking about: Fred Barton, Hubert Joseph Schlafly, or Irving Kahn?
  ├─ User: I meant Fred Barton.                 Assistant: Fred Barton worked as an actor.
  ├─ User: Hubert Joseph Schlafly, actually.    Assistant: Hubert Joseph Schlafly was an electrical engineer.
  └─ User: Irving Kahn, definitely.             Assistant: Irving Kahn was the vice-president of radio and
                                                           television at 20th Century Fox.
```

Every run writes, per story, a tree (the structure), a flat dataset (one record per relation, the
training format) and an ASCII drawing of the tree. The final dataset is in
`outputs/collapsed_datasets/` ([format](docs/overview.md#the-final-dataset)). Applied to 400
curated CoQA stories (Stage 1 with Qwen 3.7 Max, Stage 2 with DeepSeek V4 Pro), the pipeline
yields **849 clarification records** (spanning **461 distinct relations**, **2,062 top-level reply
branches**, and **2,071 complete dialogues**) across **314 stories**, released on
[Hugging Face](https://huggingface.co/datasets/Gabbar365/ClarifiGraph) alongside every
intermediate artefact.

## Evaluation and results

We ask two questions: **are the dialogues good** (Phase 1, human and LLM-judge rating) and **are
they useful** (Phase 2, training an ambiguity detector).

### Phase 1: quality, rated by humans and an LLM judge

Two annotators (the authors) independently labelled 50 generated dialogues (from 23 stories and
43 relations) on a 13-criterion rubric covering whether the question is ambiguous, whether the
clarification is good, and whether the answers are right. An LLM judge (Claude Opus 4.8, with a
three-pass blind-then-critique protocol) labelled five criteria as a third annotator (see protocol
details and caveats in [`evaluation/phase1`](evaluation/phase1)).

<a href="docs/assets/phase1_quality.svg"><img alt="Share of 50 dialogues passing each criterion, per annotator. Faithfulness and no hallucination are 98 to 100 percent; clarification leaks no answer is 66 and 72 percent." src="docs/assets/phase1_quality.svg" width="100%"></a>

| Criterion (share of 50 dialogues that pass) | Annotator R | Annotator S |
|---|---|---|
| Final answers faithful to the story | 98% | 100% |
| No hallucination anywhere | 98% | 100% |
| Final answer matches the user's choice | 92% | 100% |
| Clarification options are distinct | 90% | 96% |
| Branch answers genuinely differ | 88% | 96% |
| Each final answer complete | 84% | 92% |
| Clarifying was the right action | 78% | 78% |
| Clarification gives no answer away | 66% | 72% |

**Reading it.** The answers are grounded: both annotators rate 98–100% of dialogues faithful to
the story with no hallucinated facts, and 90–96% as offering distinct options. The weak spots are
upstream: 16–22% of dialogues over-clarify when the question can be answered as asked, and both
annotators flagged **28%** (14 of 50) as leaking or hinting at an answer in the clarification
(Annotator R's 66% pass rate reflects 14 failures plus 3 `NA` dialogues). Even though the
clarification prompt asks for option names only, the LLM occasionally adds descriptors during
Step 2b or the Step 3 rewrite.

<a href="docs/assets/phase1_agreement.svg"><img alt="Cohen's kappa per criterion for human vs human, judge vs annotator S and judge vs annotator R. Answer leakage has the highest agreement, 0.55 between humans and 0.85 between the judge and annotator S." src="docs/assets/phase1_agreement.svg" width="100%"></a>

| Cohen's κ | Human vs human | Judge vs S | Judge vs R |
|---|---|---|---|
| A1 query type | 0.33 | 0.27 | 0.13 |
| A2 prior turns resolve it | −0.03 | 0.00 | 0.00 |
| B1 right action | 0.16 | 0.13 | 0.01 |
| C1a clarification aims at the real ambiguity | 0.20 | 0.17 | 0.03 |
| C3 no answer leakage | 0.55 | **0.85** | 0.54 |

Criterion codes (A1, A2, B1, C1a, C3) and their allowed values are defined in the
[rubric quick reference](evaluation/phase1/docs/task_setup/README.md#6-quick-reference--criteria-and-the-key-gates);
full definitions with worked examples are in
[`rubric.docx`](evaluation/phase1/data/task_setup/rubric.docx).

The judge's agreement with S is close to the human–human level on every criterion, and above it
for answer leakage, the most objective one. With R it is lower on B1 and C1a. Human–human
agreement is itself modest on the judgement-heavy criteria (A1, B1, C1a), echoing Abg-CoQA's own
inter-annotator agreement (κ = 0.26). A2 is near zero for everyone only because almost every label
is "no" (94% raw agreement). On a separate balanced set of 50 ambiguous and 50 unambiguous
dialogues, the judge reached 95% two-class accuracy and recognised all 50 unambiguous ones,
including all 11 resolved only by prior turns
([details](evaluation/phase1/docs/balanced_recheck/analysis.md)).

### Phase 2: usefulness for training an ambiguity detector

We train a ModernBERT classifier to flag ambiguous user turns, once on our synthetic dialogues
and once on real Abg-CoQA dialogues, and test both on **real** Abg-CoQA. The comparison is
**matched**: at each training size both sources use the same stories, one dialogue per story,
with the same model and recipe, over 5 seeds. The test set below is every user turn in all 500
Abg-CoQA test stories: 2,095 turns, of which 4.8% are ambiguous (2,674 turns, 3.9% ambiguous,
with the full dialogue as input). Details: [`evaluation/phase2`](evaluation/phase2) and the full
[experiment ledger](evaluation/phase2/docs/experiment_ledger.md) (20 experiments).

<a href="docs/assets/phase2_detection.svg"><img alt="PR-AUC versus training stories for two input modes. Question only: synthetic is above real at all seven sizes, reaching 0.082 against a 0.048 constant guess. Full dialogue: real is above synthetic at most sizes, and both stay near a 0.058 turn-count-only baseline." src="docs/assets/phase2_detection.svg" width="100%"></a>

| Training stories | Question only: synthetic | Question only: real | Full dialogue: synthetic | Full dialogue: real |
|---|---|---|---|---|
| 82 | 0.054 ± 0.004 | 0.046 ± 0.006 | 0.057 ± 0.005 | 0.056 ± 0.007 |
| 126 | 0.054 ± 0.009 | 0.047 ± 0.007 | 0.053 ± 0.004 | 0.055 ± 0.006 |
| 167 | 0.059 ± 0.008 | 0.055 ± 0.007 | 0.043 ± 0.009 | 0.056 ± 0.004 |
| 209 | 0.069 ± 0.019 | 0.047 ± 0.010 | 0.054 ± 0.008 | 0.056 ± 0.002 |
| 250 | 0.063 ± 0.012 | 0.047 ± 0.003 | 0.050 ± 0.008 | 0.057 ± 0.003 |
| 282 | 0.063 ± 0.018 | 0.056 ± 0.011 | 0.041 ± 0.007 | 0.060 ± 0.006 |
| 312 | **0.082 ± 0.005** | 0.056 ± 0.008 | 0.045 ± 0.012 | 0.060 ± 0.007 |
| *constant guess* | *0.048* | *0.048* | *0.039* | *0.039* |

PR-AUC, mean ± std over 5 seeds (Exp 19 and Exp 20 in the ledger). *Training stories* are the
stories used out of the first 100, 150, … 400 curated ones; the ledger calls these scales 100–400.

**Reading it:**

- **Question only** (the model sees the story and the question): synthetic training beats real
  training at **all 7 sizes**, significantly at 312 stories (paired test across seeds,
  *p* < 0.001). Real training stays at or below a constant guess at 4 of the 7 sizes. The same
  pattern replicates on the non-temporal Pool A test set (synthetic ahead at 6 of 7 sizes;
  0.213 vs. 0.160 at 312 stories, *p* = 0.042).
- **Full dialogue** (the model also sees the earlier turns): real is ahead at 6 of the 7 sizes,
  significantly at 3. Neither source clearly beats a baseline that only counts turns. A likely
  cause is on our side: with *K* = 2, the ambiguous question always comes at the same depth in
  our dialogues (turn 3 in 676 of 849 records), whereas Abg-CoQA's ambiguity rate drops at turn 3.
- **The absolute numbers are low for both sources.** The best detector reaches 1.72× the PR-AUC
  of a constant guess: real ambiguity detection on Abg-CoQA is hard, and this is a modest signal,
  not a solved task.
- **What holding equal means matters.** Stories and ambiguous targets are matched, not total row
  counts: across the 312 matched stories, the full candidate training pools hold 2,197 synthetic
  versus 820 real rows (2.68×, reflecting ClarifiGraph's 2.70 records per story). Sampling one
  dialogue per story for the 312-story training split gives both sources the exact same 281
  training stories and 281 ambiguous questions, while synthetic has ~15% more training rows
  overall (720 vs. 624; all 96 extra rows are unambiguous prior-turn rows). The result therefore
  compares dialogues as produced per story rather than equalised example counts.

In short: **matched story for story, generated data is at least competitive with
human-annotated data for training an ambiguity detector, and it costs no annotation.** Making the
full-dialogue setting work is open; varying *K* per dialogue is the first thing to try.

## Scope and limitations

A static knowledge graph captures *which entity* a question is about, not *when*. Mapped onto
the ambiguity types reported in the Abg-CoQA paper:

| Abg-CoQA ambiguity type | Share | Covered? |
|---|---|---|
| Coreference ("Who is *he*?") | 49% | **Yes**: competing entities are separate nodes sharing a relation |
| Time dependency ("before or after event E?") | 23% | **No**: edges carry no time |
| Answer type | 16% | **Partly**: only when the graph holds facts at different levels of detail |
| Event reference | 12% | **Yes**: several agents of one kind of event |

So the pipeline targets roughly **65–70%** of the ambiguity Abg-CoQA annotates. For the same
reason we run it only on stories whose ambiguity is not about time. Of the 628 Abg-CoQA training
stories that contain an ambiguous turn, 550 have been marked so far (each by one annotator; the
third batch by an LLM, with its "about time" marks checked by a person), and the 474 not about
time are the ones we use ([how](data/dataset-prep)).

Other limitations:

- **Multi-hop clarification is rare in practice.** It needs chains of relations in the graph; in
  CoQA graphs nearly every ambiguity is a single "which one?" (7 multi-hop branches across 6 of
  the 849 records).
- **Location chains are flattened on purpose.** Step 4 merges a building and the district it sits
  in as one answer, so spatial multi-hop clarifications do not survive; chains about people,
  roles or authorship do.
- **Quality depends on the graph.** Missed or wrong triples in Stage 1 mean missed or false
  ambiguities in Stage 2, which Step 4 can only partly repair.
- **The evaluation is small.** Phase 1 rates 50 dialogues in one judging run; Phase 2's test
  sets hold about 100 ambiguous turns.

## Repository map

Every folder has a `README.md` that lists what is in it. Start with the one for the part you need.

| Path | What is there |
|---|---|
| [`src/run_pipeline.py`](src/run_pipeline.py) | One command for both stages; passes Stage 1's graph to Stage 2 |
| [`src/kg_extraction/`](src/kg_extraction) | Stage 1: story → knowledge graph (coreference, triples, entity and relation merging) |
| [`src/dialogue_generation/`](src/dialogue_generation) | Stage 2: graph → clarification dialogues, Steps 1–4 |
| [`docs/`](docs) | Pipeline docs: [overview](docs/overview.md), [Stage 1](docs/kg_extraction.md), [Stage 2](docs/dialogue_generation.md); README figures and their [generator](docs/assets/make_figures.py) |
| [`data/`](data) | Example inputs; [`external/`](data/external) for downloaded datasets; [`dataset-prep/`](data/dataset-prep) for how our stories were built and curated |
| [`evaluation/phase1/`](evaluation/phase1) | Quality: rubric, human labels, LLM-judge labels, agreement |
| [`evaluation/phase2/`](evaluation/phase2) | Usefulness: data builders, Kaggle training notebooks, experiment ledger |

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/Reevu25/ClarifiGraph.git
cd ClarifiGraph
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env        # then fill it in, see below
```

**Credentials** go in `.env` at the repo root ([`.env.example`](.env.example) lists them all):

- **Stage 1** needs `OPENROUTER_API_KEY` and a Neo4j database (`NEO4J_URI`, `NEO4J_USERNAME`,
  `NEO4J_PASSWORD`; a free [Neo4j Aura](https://neo4j.com/cloud/aura/) instance works).
  ⚠️ Stage 1 **empties the database before every story**, so use one that holds nothing else.
- **Stage 2** uses Gemini (falling back to GROQ) if either key is set, and OpenRouter otherwise.
  Their lines in `.env.example` are commented out: uncomment only the keys you have, because a
  placeholder counts as a key. On OpenRouter, Stage 2's default model is `deepseek/deepseek-v4-pro`
  (paid); choose another with `--stage2-args "--model openrouter/<model-id>"`. Details:
  [choosing the LLM](docs/dialogue_generation.md#choosing-the-llm).

**Datasets.** Download CoQA and Abg-CoQA into `data/external/` (sources in
[`data/external/README.md`](data/external/README.md)). Stage 2 reads story text from
`coqa-train-v1.0.json`, so it is needed even for the example run. Then build the default input of
628 stories. On Windows PowerShell, type `curl.exe` instead of `curl`.

```bash
curl -L -o data/external/coqa-train-v1.0.json https://downloads.cs.stanford.edu/nlp/data/coqa/coqa-train-v1.0.json
curl -L -o data/external/coqa_abg_train.json https://raw.githubusercontent.com/MeiqiGuo/AKBC2021-Abg-CoQA/main/abg-coqa/coqa_abg_train.json
curl -L -o data/external/coqa_abg_test.json https://raw.githubusercontent.com/MeiqiGuo/AKBC2021-Abg-CoQA/main/abg-coqa/coqa_abg_test.json
python data/dataset-prep/dataset-builder/build_ambiguous_stories.py
```

## Running the pipeline

Run every command from the repo root. Stage 1's default model (`qwen/qwen3.7-max`) is a paid
OpenRouter model, and Stage 1 needs the Neo4j database from Setup. Start with one example story,
then all three:

```bash
python src/run_pipeline.py --input data/example_stories.json --stage1-args "--limit 1"
python src/run_pipeline.py --input data/example_stories.json
```

Then the 474 curated stories (the ones we use), or all 628, including those whose ambiguity is
about time. These are long, paid runs:

```bash
python src/run_pipeline.py --stage1-args "--ids-file data/dataset-prep/non-temporal_curation/kept_ids.txt"
python src/run_pipeline.py
```

Other common options:

```bash
python src/run_pipeline.py --stage2-args "--prior-turns 0"      # ambiguous question first, no prior turns (*)
python src/run_pipeline.py --skip-stage1 --story-ids id1,id2    # reuse an extracted graph
python src/run_pipeline.py --dry-run                            # print both commands, run neither
```

(*) On an `outputs/` folder made with another `--prior-turns` value, delete the Step 2–4 output
folders first, or Steps 3–4 keep the old dialogues
([details](docs/dialogue_generation.md#re-running-and-resuming)).

Both stages **resume**: re-running skips stories already done, so an interrupted run can simply
be started again. Each story makes a few dozen LLM calls, so try a few stories before a full run
(`--stage1-args "--limit N"`). A story that fails in Stage 1 is listed at the end of Stage 1;
Stage 2 skips it with `Stage 1 failed for story <id>`, and re-running retries it.
The runner's options are in [`docs/overview.md`](docs/overview.md); every option of each stage is
in [`docs/kg_extraction.md`](docs/kg_extraction.md) and
[`docs/dialogue_generation.md`](docs/dialogue_generation.md).

## Reproducing the evaluation

- **Phase 1** agreement tables and side-by-side viewers:
  [`evaluation/phase1/README.md`](evaluation/phase1/README.md). No LLM calls needed; the labels are
  committed.
- **Phase 2** data builders and Kaggle notebooks:
  [`evaluation/phase2/README.md`](evaluation/phase2/README.md).
- **README figures:** `python docs/assets/make_figures.py` regenerates the three result charts from
  the committed results (standard library only).

## Citation

If you use ClarifiGraph or its dataset in your work, please cite the paper (arXiv preprint
forthcoming) and repository:

```bibtex
@misc{maity2026clarifigraph,
  title        = {ClarifiGraph: Generating Clarification Dialogues from the Structure of Story Knowledge Graphs},
  author       = {Reevu Maity and Subham Anand},
  year         = {2026},
  howpublished = {\url{https://github.com/Reevu25/ClarifiGraph}}
}
```

## Contributing

Issues and pull requests are welcome. Every folder's `README.md` explains its files; please update
it when you add or move one.

## License

The code is released under the [MIT License](LICENSE). We don't redistribute the CoQA or
Abg-CoQA files: download them into `data/external/`. Some committed files do contain the text of
a few CoQA stories: the Phase 1 evaluation files (31 stories), the example inputs, and a 2-entry
Abg-CoQA excerpt with its license next to it. Each story keeps the license of its CoQA source:
CC BY-SA 4.0 (Wikipedia, Gutenberg), Apache 2.0 (CNN), RACE's terms (non-commercial research
only), or the MSR-LA (MCTest). The same licenses apply to any dialogues you generate from CoQA
stories.

## Acknowledgements

We thank Abhishek Khadanga and Aritra Ambudh Dutta for productive discussions and contributions
during the initial phase of the project.

Built on [CoQA](https://stanfordnlp.github.io/coqa/) (Reddy et al., 2019) and
[Abg-CoQA](https://github.com/MeiqiGuo/AKBC2021-Abg-CoQA) (Guo et al., 2021).