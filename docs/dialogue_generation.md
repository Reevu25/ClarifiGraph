# Stage 2 — dialogue generation

Finds ambiguous relations in each story's knowledge graph and turns them into multi-turn
clarification dialogues. Code: [`src/dialogue_generation/`](../src/dialogue_generation). How it
fits with Stage 1: [`overview.md`](overview.md).

**In:** Stage 1's graph file (`outputs/kg/coqa_abg_kg.json`) and the CoQA file (story text).
**Out:** the final dataset in `outputs/collapsed_datasets/`, one file per story.

## Contents

- [Running it](#running-it)
- [Options](#options)
- [Choosing the LLM](#choosing-the-llm)
- [The steps](#the-steps)
- [Outputs](#outputs)
- [Re-running and resuming](#re-running-and-resuming)
- [Known caveats](#known-caveats)

## Running it

Usually through the runner, which also runs Stage 1: put Stage 2 flags in `--stage2-args`
(see [`overview.md`](overview.md)). The runner sets `--graph` itself, and `--story-ids` has its own
runner flag.

To run Stage 2 alone, run it as a module from `src/`, because it uses relative imports:

```bash
cd src
python -m dialogue_generation.run_kg_pipeline_v2                          # every story in the graph
python -m dialogue_generation.run_kg_pipeline_v2 --story-ids id1,id2      # some stories
python -m dialogue_generation.run_kg_pipeline_v2 --prior-turns 0          # ambiguous question first
python -m dialogue_generation.run_kg_pipeline_v2 --model openrouter/deepseek/deepseek-v4-pro --openrouter-provider deepseek
```

Each story makes a few dozen LLM calls (see [LLM calls per step](#llm-calls-per-step)), so try a
few stories before a full run.

## Options

`src/dialogue_generation/run_kg_pipeline_v2.py`:

| Flag | Default | What it does |
|---|---|---|
| `--graph` | `outputs/kg/coqa_abg_kg.json` | Knowledge-graph file from Stage 1. |
| `--story-ids` | every story in the graph | Comma-separated ids to process. Ids not in the graph are skipped with a warning. |
| `--coqa-path` | `data/external/coqa-train-v1.0.json` | CoQA file the story text is read from. Every story id must be in it. |
| `--prior-turns` | `2` | K: how many ordinary question–answer turns come before the ambiguous question (Step 2a). `0` puts the ambiguous question first. |
| `--skip-step1` … `--skip-step4` | off | Don't run that step for stories where it isn't already done. See [caveats](#known-caveats) before skipping Step 3. |
| `--dotenv-path` | see [Choosing the LLM](#choosing-the-llm) | Read keys from this `.env` file instead of the default locations. Variables already set in the environment are still used. |
| `--gemini-api-key` | from the environment / `.env` | Gemini key. |
| `--model-flash` | `gemini-3-flash-preview` | Gemini model for Step 2 (2a and 2b). Gemini only. |
| `--model-pro` | `gemini-3.1-pro-preview` | Gemini model for Steps 3 and 4. Gemini only. |
| `--groq-api-key` | from the environment / `.env` | GROQ key. |
| `--groq-model` | `openai/gpt-oss-120b` | GROQ model, tried first, then any models set in `.env`. The default is used only if neither sets one. |
| `--openrouter-api-key` | from the environment / `.env` | OpenRouter key. Passing it on the command line means GROQ is never used. |
| `--openrouter-model` | `deepseek/deepseek-v4-pro` | OpenRouter model, tried first, then any models set in `.env`. The default is used only if neither sets one. |
| `--model` | none | Shorthand: `openrouter/<model-id>` sets `--openrouter-model` and, like `--openrouter-api-key`, means GROQ is never used. |
| `--openrouter-provider` | none | Use OpenRouter only, routed only to this upstream provider (e.g. `deepseek`; comma-separated for several). Gemini and GROQ are never used. |

## Choosing the LLM

Two LLM clients are built at start-up: one for Step 2, one for Steps 3–4. Which backend each
uses is decided **once, from which keys are found**, not per request:

| You pass | Backend used |
|---|---|
| `--openrouter-provider` | **OpenRouter only.** |
| `--openrouter-api-key` or `--model openrouter/…` | **Gemini** if a Gemini key is found anywhere; otherwise **OpenRouter**. GROQ is never used. |
| none of these | **Gemini**, falling back to **GROQ** on any failed request, if either key is found; otherwise **OpenRouter**. |

So OpenRouter is never a fallback after a failed request: it is used only when it is the chosen
backend. **To use OpenRouter only,** pass `--openrouter-provider`, or make sure no Gemini or GROQ
key is set. A placeholder value left in `.env` (like `GEMINI_API_KEY=...`) counts as a key.

The Flash/Pro split applies to Gemini only. With GROQ or OpenRouter, every step uses the same
model list.

**Where keys are read from**, for each backend (`GEMINI`, `GROQ`, `OPENROUTER`):

1. The command-line flag, if given. Nothing else is read.
2. Otherwise, all of these, in this order, duplicates removed:
   `<NAME>_API_KEYS` (a list, which may be a multi-line `{ … }` block in `.env`), then
   `<NAME>_API_KEY_1`, `<NAME>_API_KEY_2`, …
3. Only if step 2 found nothing: `<NAME>_API_KEY`. Exception: for OpenRouter, an
   `OPENROUTER_API_KEY` line in a `.env` file is read in step 2, together with the lists.

`.env` files are read from `--dotenv-path` if given; otherwise from the current folder, then the
repo root, then `src/dialogue_generation/`. A value already set in the environment is not
overwritten. With several keys, a rate-limited or failing key is skipped and the next one tried.
OpenRouter waits out a rate limit of up to 120 s on the same key and model; if a longer wait is
asked for, it moves on to the next key or model, and the step fails if none is left.

## The steps

| Step | What it does | LLM | Output folders under `outputs/` |
|---|---|---|---|
| 0 | Story text from CoQA | none | `stories/` |
| 1 | Find ambiguous relations, build clarification trees | none | `algo_ambiguity_tree/` |
| 2a + 2b | Prior turns, then the dialogue for every branch | Step 2 client | `conversational_ambiguity_trees/`, `conversational_datasets/`, `tree_visualizations/` |
| 3 | Rewrite the turns to sound natural | Steps 3–4 client | `postprocessed_ambiguity_trees/`, `postprocessed_datasets/`, `postprocessed_tree_visualizations/` |
| 4 | Check every ambiguity against the story; drop false ones | Steps 3–4 client | `collapsed_ambiguity_trees/`, `collapsed_datasets/`, `collapsed_tree_visualizations/` — **the final dataset** |

If a story fails at Step 1 or 2, its later steps are skipped. If it fails at Step 3, Step 4 still
runs.

**Step 0 — story text.** Copies each story's text out of CoQA, so later prompts can show it. A
story is found by its CoQA `id`, or, failing that, by treating a numeric id as an index into the
file. Stage 1's own copy of the text is not used.

**Step 1 — find ambiguities** (`kg_pipeline/step1_ambiguity_detection/`). No LLM.

- **Candidates.** A relation that two or more *different* entities have in the graph is a
  candidate ambiguity: if two people both `WORKED_AS` something, "What did he work as?" can't be
  answered without asking who. Relation names are compared exactly.
- **Clarification tree.** For each candidate, it starts from the node closest to all the
  entities (their nearest common ancestor) and walks the graph toward the answers. Wherever more
  than one answer can still be reached, it adds a clarification ("which one?"); each branch ends
  in its answer. Entities in separate parts of the graph are offered side by side in the first
  clarification.
- **Multi-hop.** When the walk reaches a node that is an answer itself *and* leads on to another
  answer through a different relation, that branch gets a second clarification. This depends on
  the graph's shape and is rare in CoQA stories.
- **Cycles.** On graphs with cycles, two guards keep the walk from looping: a path never revisits
  a node, and at most 3 clarification turns are asked before the remaining answers are given
  together. Neither changes anything on a graph without cycles.
- **Clean-up.** Forks whose branches all reach the same answer are collapsed; so are nested forks
  that repeat a choice already made higher up, and options that only lead to an answer another
  option already gives. Each option is then relabelled with the entity that actually owns its
  answer, and options naming the same entity are merged.

After clean-up, many candidates have a single answer left. In our runs, about a third of them;
they are dropped at the start of Step 2, before any LLM call.

**Step 2a — prior turns** (`kg_pipeline/step2a_prior_turns/`). Abg-CoQA's ambiguous questions
come mid-dialogue, so K ordinary question–answer turns are written to come first. They are the
same for every branch of a relation. Three checks keep them from giving the answer away:

1. **Fact selection:** the turns come only from graph facts in which no competing entity
   appears (including possessives like "Albert Einstein's Parents"), preferring facts about
   things above the fork and spreading them across different entities.
2. **Name check:** the written turns are scanned for any competing entity's name.
3. **Context judge** (in Step 2b, once the opening question exists): an LLM decides whether the
   turns already point to one candidate, directly or by implication, or bind the question's
   "it" / "that one" to an entity in the turns. It acts only on a clear "resolved" verdict.

If a check fails, that relation's prior turns are removed and its ambiguous question comes first
(K = 0). If fewer than K suitable facts exist, the relation gets fewer turns.

**Step 2b — write the dialogue** (`kg_pipeline/step2_dialogue_generation/`).

- **Opening question.** Written while seeing every branch's answer (and the prior turns), so it
  is one question that all branches genuinely answer and is ambiguous only about *which* entity
  is meant. The same call checks two things:
  - If all branches lead to the same answer, including one fact seen from both ends ("A spoke to
    B" / "B spoke to A"), the relation isn't really ambiguous and is dropped.
  - If the question as written points at one obvious entity in the story (e.g. "Who's he?" when
    one man dominates it), the LLM rewrites it once; if it still does, the relation is dropped.
- **The rest of each branch.** The clarification question names the options and nothing else, so
  it never hints at an answer; then the user's reply and the final answer.
- **De-duplication.** Within a relation, branches whose dialogue from the ambiguous question
  onward is the same are merged. A relation left with fewer than 2 branches is dropped.

**Step 3 — make it natural** (`kg_pipeline/step3_postprocessing/`). One LLM call per relation
rewrites all its turns into natural conversation, keeping the options by name only. The tree's
structure must stay the same. If the response can't be parsed, or it drops a branch or a turn,
the original relation is kept. The prior turns are copied back from Step 2 unchanged.

**Step 4 — remove false positives** (`kg_pipeline/step4_false_positive_collapse/`). Works from the
deepest clarifications up. For each clarification whose options all lead straight to an answer:

1. **Remove wrong options:** about a different entity than named, a duplicate of another option,
   not supported by the story, or a trivial restatement of the question.
2. **Merge options that state the same fact** (a town vs its residents; one event described from
   both sides), keeping the most complete one.
3. **Merge granularity splits:** options where one physically contains the other (a town vs a
   building in it) become one answer.

Each pass is conservative: when in doubt, or if the response can't be parsed, nothing changes.
When options are removed, the clarification question is rewritten to name only the remaining
ones. If only one option is left, that clarification becomes a plain answer, and a relation with
no clarification left is dropped.

### LLM calls per step

Per relation that reaches the step:

| Step | Calls |
|---|---|
| 2a | 1 per prior turn (K), 2 more if a response isn't valid JSON |
| 2b | 1 for the opening question (2 if it is rewritten), 1 per clarification, 1 per option (the reply), 1 per answer, 1 for the context judge if there are prior turns, and 1 per extra relation used inside a multi-hop branch |
| 3 | 1 |
| 4 | up to 3 per clarification whose options are all answers |

## Outputs

All under `outputs/` at the repo root (gitignored). `<id>` is the story id.

| Step | Tree | Dataset | Drawing |
|---|---|---|---|
| 0 | — | `stories/story_<id>.txt`, `.json` | — |
| 1 | `algo_ambiguity_tree/algo_ambiguity_tree_<id>.json` | — | — |
| 2 | `conversational_ambiguity_trees/conversational_dataset_ambiguity_tree_<id>.json` | `conversational_datasets/conversational_dataset_<id>.json` | `tree_visualizations/conversational_dataset_tree_visualization_<id>.txt` |
| 3 | `postprocessed_ambiguity_trees/postprocessed_ambiguity_tree_<id>.json` | `postprocessed_datasets/postprocessed_dataset_<id>.json` | `postprocessed_tree_visualizations/postprocessed_tree_visualization_<id>.txt` |
| 4 | `collapsed_ambiguity_trees/collapsed_ambiguity_tree_<id>.json` | `collapsed_datasets/collapsed_dataset_<id>.json` | `collapsed_tree_visualizations/collapsed_tree_visualization_<id>.txt` |

A story with no ambiguous relation left still gets its files: empty trees and an empty dataset.

**The final dataset** (`collapsed_datasets/`): a list with one record per ambiguous relation.
A real record, shortened to its first branch (the other two are Hubert Joseph Schlafly and
Irving Kahn):

```json
{
  "story_id": "3jpsl1dz5szwrvsrrstap8d824han0",
  "target_relation": "WORKED_AS",
  "ambiguous": true,
  "ambiguous_user_question": "What job did one of the co-creators of the teleprompter have?",
  "clarification_question": "Which co-worker are you asking about: Fred Barton, Hubert Joseph Schlafly, or Irving Kahn?",
  "branches": [
    {
      "reply": "I meant Fred Barton.",
      "ambiguous": false,
      "final_answer": "Fred Barton worked as an actor.",
      "prior_turns": [
        {"speaker": "user", "text": "In which country is Chicago?"},
        {"speaker": "assistant", "text": "Chicago is in the USA."},
        {"speaker": "user", "text": "What did the co-workers create?"},
        {"speaker": "assistant", "text": "They created the teleprompter."}
      ]
    }
  ]
}
```

- `prior_turns` is the same on every top-level branch, so each branch is a complete dialogue on
  its own. It is `[]` when the relation has none.
- A branch with a second clarification (multi-hop) has `"ambiguous": true`, its own
  `clarification_question` and its own `branches` instead of `final_answer`. Nested branches
  carry `prior_turns: []`.

**The Step 2 and Step 3 datasets** use a flat format instead: one record per path through the
tree, `{"story_id", "target_relation", "dialogue": [{"speaker", "text"}, …], "prior_turns_count"}`,
with the prior turns already at the start of `dialogue`. Step 2's records also carry
`prior_turns_k`, the K requested.

**The trees** keep the structure: an ambiguous node has `clarification_options` (Step 1:
`clarificationOptions`) and a `user` map from each option to its branch; a leaf has `FinalAnswer`,
the graph answer as `[object, relation]` pairs. From Step 2 on, nodes also carry the text:
`initial_question`, `clarification_question`, `user_reply`, `final_answer_text`, and the
relation's `prior_turns` on its root.

**Logs** (`pipeline_logs/`): each run writes `kg_pipeline_v2_<timestamp>.txt` (everything printed)
and `kg_pipeline_v2_summary_<timestamp>.json`, keyed by story id. Each entry records every step's
outcome (`ok`, `failed`, `skipped`, `skipped-existing`), the time taken, and for Step 2 what
happened to each relation's prior turns:

| Field | Meaning |
|---|---|
| `status` | `kept` (has prior turns), `degraded` (survived with none) or `dropped` (relation removed) |
| `k_prime` | how many prior turns it ended up with |
| `reason` | `ok`; `no_neutral_edges` (no suitable fact in the graph); `name_leak:<entity>` (the name check fired); `judge_resolved` (the context judge fired) |

## Re-running and resuming

Before running a step for a story, the pipeline checks that step's files in `outputs/`. If they
exist and have the right structure, the step is skipped. So an interrupted run can simply be
started again, and a corrupted file is regenerated.

The checks look at structure, not content, and each step is checked on its own:

| You change | What happens | What to do |
|---|---|---|
| The code or prompts | Nothing is re-run. | Delete the output folders of the first changed step and every step after it. |
| `--prior-turns` | Step 2 re-runs. Steps 3 and 4 do **not**: they still look done, so the final dataset keeps the old K. | Also delete the story's Step 3 and Step 4 files (`postprocessed_*`, `collapsed_*`). |
| The graph or story text, keeping the same id | Nothing is re-run. | Delete that story's files from Step 1 on. |

## Known caveats

- **`--skip-step3` on a new story makes Step 4 fail.** Step 4 reads Step 3's tree, so it needs
  Step 3's output to exist.
- **Step 3 keeps a changed structure.** If the rewrite changes an option list, an answer or an
  `ambiguous` flag, the change is kept and only a warning is logged. Only a dropped branch or turn
  makes it keep the original.
- **Step 4 never audits the top of a multi-hop tree.** It checks only clarifications whose options
  all lead straight to answers, so the first question of a tree with a surviving second
  clarification is not checked.
- **Failed Stage 1 stories.** A story that failed in Stage 1 is stored in the graph file as an
  error. Stage 2 logs `Stage 1 failed for story <id>`, skips it, and lists it under `Failed` in
  the final summary. Re-run Stage 1, which retries it, then Stage 2.
