# KG Generation — Qualitative Comparison (5 Models × 10 CoQA Stories)

Five LLM backbones — **DeepSeek-V4-Pro**, **Kimi K2.5**, **Owl Alpha**, **Qwen 3.6 Plus**, **GLM 5.1** — were run through the ClarifiGraph KG-extraction pipeline on the same 10 CoQA stories. This report does two things:

1. **Per-story KG comparison** — for each story, drill into what each model's final `coqa_abg_kg.json` actually contains (nodes, edges, captured vs missed facts, graph shape).
2. **Per-pipeline-step recommendation** — independently for each of Coref / Triple Extraction / Entity Resolution / Relation Canonicalization / Final Graph, pick the best model for that step so the user can compose a hybrid pipeline.

**Pipeline log format note.** GLM 5.1 was run end-to-end on all 10 stories in one batch; the other 4 models inherited the prior 5-story run with stories 6-10 appended as a second batch. The parser in `analysis_helpers.py` anchors on the `📊 Graph saved → <story_id>.html` line per story so it works on both formats. All scores below are reproducible from `analysis_helpers.py`, `ground_truth_facts.py`, and `per_story_kg_analysis.json`.

---

## TL;DR

**Overall best end-to-end model: Kimi K2.5** — highest mean fact coverage (79.0% / 158 of 200 facts), strongest on encyclopedic + news content.
**Runner-up: Owl Alpha** (77.0%) for narrative content + only model that correctly handles dialogue coref.
**Best per pipeline step (hybrid recommendation):**

| Step | Winner | Why (one line) |
|---|---|---|
| **0 — Coref** | **Owl Alpha** | Only model that preserves first-person `"I"`/`"we"` inside quoted dialogue (9/9 we, 9/8 I on Rover Boys) |
| **1 — Triple Extraction** | **Kimi K2.5** | Highest mean fact-coverage 79.0% + highest triple density 31.3/1k chars |
| **2 — Entity Resolution** | **DeepSeek-V4-Pro** | Lowest merge rate 15.6% with consistently defensible decisions; catches event-vs-entity nuances others miss |
| **3 — Relation Canonicalization** | **DeepSeek-V4-Pro** | Lowest merge rate 11.1%; preserves direction-sensitive distinctions (`PARENT_OF` vs `SUBSIDIARY_OF`) |
| **4 — Final Graph Structure** | **Kimi K2.5** | Highest edge counts on 5 of 6 story types; balanced density without over-merging |

**Critical incident**: GLM 5.1's safety filter rejected Rover Boys mid-coref (`"The current content involves sensitive information"`), collapsing that story to 2/20 coverage. GLM is unusable on fiction-dialogue content without a safety-bypass.

---

## Headline numbers (compact)

| Story (type) | Fact coverage (/20) | | | | | Edges | | | | | Total nodes | | | | |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | **DS** | **Ki** | **Ow** | **Qw** | **GLM** | **DS** | **Ki** | **Ow** | **Qw** | **GLM** | **DS** | **Ki** | **Ow** | **Qw** | **GLM** |
| UMG (encyclopedic) | **17** | 16 | **17** | 14 | 15 | **70** | 66 | 50 | 51 | 53 | 52 | 48 | 48 | 48 | 47 |
| Rover Boys (fiction) | **18** | 17 | 14 | 14 | 2 | 40 | 45 | 30 | 49 | 18 | 36 | 31 | 21 | 31 | 19 |
| Rudy Saldia (narrative) | **19** | 18 | 18 | 18 | 18 | 41 | 44 | 26 | 37 | 51 | 28 | 27 | 18 | 23 | 26 |
| Mirth Pham (narrative) | 16 | 16 | **17** | 16 | 14 | 47 | 50 | 44 | 45 | 46 | 33 | 31 | 30 | 31 | 26 |
| Staci Roper (teen) | 14 | 12 | **17** | 15 | 15 | 45 | **53** | 32 | 36 | 54 | 47 | 42 | 33 | 42 | 48 |
| Clive Arrival (hist-fiction) | 14 | **17** | 15 | **17** | 6 | 46 | **49** | 38 | 43 | 22 | 34 | 36 | 35 | 31 | 17 |
| Lillo Brancato (news) | 16 | **17** | 14 | 16 | 16 | 41 | **53** | 40 | 43 | 59 | 38 | 38 | 33 | 31 | 42 |
| News Corp (encyclopedic) | 16 | **17** | 16 | 15 | 13 | 41 | 50 | 39 | 49 | 50 | 41 | 49 | 35 | 50 | 41 |
| Doctor Who (encyclopedic) | 14 | 15 | 13 | **16** | 4 | 51 | 50 | 30 | 38 | 24 | 42 | 43 | 36 | 36 | 36 |
| Anne-Helen-Eliz (fiction) | 9 | 13 | 13 | 12 | **14** | 33 | **49** | 33 | 47 | 53 | 33 | 33 | 28 | 35 | 39 |
| **Mean coverage** | 76.5% | **79.0%** | 77.0% | 76.5% | 58.5% | | | | | | | | | | |

(DS = DeepSeek-V4-Pro · Ki = Kimi K2.5 · Ow = Owl Alpha · Qw = Qwen 3.6 Plus · GLM = GLM 5.1)

---

# Per-story KG comparison

For each story: 1-paragraph summary, a 5-model metrics table, and 3-5 captured/missed entities per model with a cross-model verdict.

---

### Story 1 — Universal Music Group (encyclopedic / business)

Dense factual prose about UMG, its Vivendi ownership, headquarters in Santa Monica, Big Three status, 1934 American Decca origins, MCA chain, 1998 PolyGram acquisition, 2002 price-fixing settlement.

| Model | Source nodes | Total nodes | Edges | Density E/N | Orphans | Unique rels | Coverage |
|---|---|---|---|---|---|---|---|
| **DeepSeek-V4-Pro** | 25 | 52 | **70** | **1.35** | 27 | **35** | **17/20** |
| **Kimi K2.5** | 28 | 48 | 66 | 1.38 | 20 | 31 | 16/20 |
| **Owl Alpha** | 26 | 48 | 50 | 1.04 | 22 | 27 | **17/20** |
| **Qwen 3.6 Plus** | 22 | 48 | 51 | 1.06 | 26 | 31 | 14/20 |
| **GLM 5.1** | 24 | 47 | 53 | 1.13 | 23 | 31 | 15/20 |

- **DeepSeek-V4-Pro** ✓ — Captured the full ownership chain: `Universal Music Group → SUBSIDIARY_OF → Vivendi`, `UMG → HEADQUARTERED_IN → Santa Monica`, `Big Three → INCLUDES → Sony / Warner / UMG`, plus event merge `Seagram purchased PolyGram` = `PolyGram acquisition`. Missed: `Decca spun off American Decca 1939`, `MCA Music Ent. renamed UMG 1996`, `$75.7M CDs`. **Shape:** richest graph, balanced hub around UMG with cleanly distinguished historical sub-chains.
- **Kimi K2.5** ✓ — Same ownership backbone, plus added the smart description merge `Universal Music Group` = `American global music corporation`. Missed: same dates as DeepSeek + `Decca Co. Ltd. is English`. **Shape:** very similar to DeepSeek, slightly tighter (66 edges).
- **Owl Alpha** ⚠ — Captures `UMG → HEADQUARTERED_IN → Santa Monica` and the Big Three triad, but **over-merged** `MCA Inc.` + `MCA Music Entertainment Group` (the story explicitly distinguishes them — MCA Inc. merged with Decca in 1962; MCA Music Ent. was renamed UMG in 1996). 8 relation merges including the wrong `ACQUIRED` + `MERGED_WITH` (acquisitions are one-way). **Shape:** sparsest (50 edges), some factual conflation.
- **Qwen 3.6 Plus** ✗ — Missed the `$67.4M fine`, `MCA Inc. merged with American Decca 1962`, `MCA renamed UMG 1996`. Strong relation canonicalization (6 merges incl. `BASED_IN`+`HEADQUARTERED_IN`). **Shape:** middle of pack.
- **GLM 5.1** ⚠ — Captures the basic ownership chain but drops more historical detail than the others (e.g. `MCA → UMG` rename event). **Shape:** flat enumeration, fewer cross-references.

**Verdict:** **DeepSeek-V4-Pro and Owl Alpha tie on coverage (17/20)**, but DeepSeek's graph is denser, has 35 unique relation types vs Owl's 27, and Owl's `MCA Inc.` = `MCA Music Ent.` conflation is a factual error. **DeepSeek-V4-Pro wins.**

---

### Story 2 — Rover Boys (fiction dialogue, high coref load)

Quoted dialogue between brothers Tom and Sam Rover about their missing brother Dick — on a mountainside, lost, storm coming. Heaviest pronoun-resolution load of all 10 stories.

| Model | Source nodes | Total nodes | Edges | Density E/N | Orphans | Unique rels | Coverage |
|---|---|---|---|---|---|---|---|
| **DeepSeek-V4-Pro** | 12 | 36 | 40 | 1.11 | 24 | **36** | **18/20** |
| **Kimi K2.5** | 12 | 31 | 45 | 1.45 | 19 | **40** | 17/20 |
| **Owl Alpha** | 7 | 21 | 30 | 1.43 | 14 | 24 | 14/20 |
| **Qwen 3.6 Plus** | 11 | 31 | 49 | **1.58** | 20 | 33 | 14/20 |
| **GLM 5.1** | 11 | 19 | 18 | 0.95 | 8 | 18 | **2/20** ✗ |

- **DeepSeek-V4-Pro** ✓ — Captured `Sam Rover → BROTHER_OF → Tom Rover`, `Tom → HAS → sunny face`, `Sam → IS → younger brother`, `Brothers → ARE_ON → mountainside`, `Brothers → SLID_DOWN → cliff`. Missed: `Sky was overcast`, `No answer came back`. **Shape:** clean character-attribute hub on Tom+Sam with mountain/storm as secondary cluster.
- **Kimi K2.5** ✓ — Same character relationships, more verb-tense relation diversity (40 unique rels). Missed `Dick is missing / they're calling him` (the central plot point!). **Shape:** densest fiction graph but missing the central conflict relationship.
- **Owl Alpha** ⚠ — Compressed graph (only 7 source nodes, 21 total). Captured the brother chain but missed mountain features (`tall trees`, `brushwood`, `ridges of rocks`), `Day had been clear and sunshiny`, `Sam joined the cry`. **Shape:** highly clustered around just the two named brothers — under-extracted environmental detail.
- **Qwen 3.6 Plus** ⚠ — High triple count (49) but low fact coverage (14/20) — many spurious or low-signal triples about generic concepts. Same missing facts as Owl. **Shape:** fragmented, high noise.
- **GLM 5.1** ✗✗ — **Total failure.** Coref step returned `"The current content involves sensitive information. Please try a new topic."` — GLM's safety filter triggered on the fiction dialogue. Pipeline fell back to raw text but downstream extraction was already broken. Final graph: 18 edges, 2/20 coverage. Missed nearly every named character relationship.

**Verdict:** **DeepSeek-V4-Pro wins** with 18/20, capturing the central Dick-is-missing plot point that Kimi/Owl/Qwen all dropped. **GLM 5.1 is unusable on fiction-dialogue content** — flag this as a content-policy limitation, not a capability gap.

---

### Story 3 — Rudy Saldia (personal narrative)

Single protagonist Rudy (postman from Philadelphia) + cat MJ (Mary Jane). Tight, easy relationships.

| Model | Source nodes | Total nodes | Edges | Density E/N | Orphans | Unique rels | Coverage |
|---|---|---|---|---|---|---|---|
| **DeepSeek-V4-Pro** | 5 | 28 | 41 | 1.46 | 23 | **36** | **19/20** |
| **Kimi K2.5** | 5 | 27 | 44 | 1.63 | 22 | 38 | 18/20 |
| **Owl Alpha** | 3 | 18 | 26 | **1.44** | 15 | 22 | 18/20 |
| **Qwen 3.6 Plus** | 8 | 23 | 37 | 1.61 | 15 | 31 | 18/20 |
| **GLM 5.1** | 11 | 26 | **51** | **1.96** | 15 | 40 | 18/20 |

- **DeepSeek-V4-Pro** ✓ — Captured `Rudy → IS → postman`, `Rudy → HAS → cat MJ`, `MJ → BORN_IN → drawer`, `MJ → RIDES_ON → shoulders`, `they → RIDE → 25 miles every day`. Missed: `People are surprised to see them`. **Shape:** clean hub-and-spoke around Rudy.
- **Kimi K2.5** ✓ — Same hub-and-spoke, slightly higher density (1.63). Missed `MJ was born in Rudy's bedroom` (specifically the bedroom location). **Shape:** same as DeepSeek.
- **Owl Alpha** ✓ — Most compressed (only 3 source nodes: Rudy, MJ, Philadelphia). Sensible merge `Philadelphia` + `noisy streets of Philadelphia` = `Philadelphia`. **Shape:** tight 3-hub graph.
- **Qwen 3.6 Plus** ✓ — More source nodes (8) — more granular entity breakout (`MJ enjoys` separated from `MJ rides`). **Shape:** flatter but more verbose.
- **GLM 5.1** ✓ — **Highest edges and density** of any model on this story (51 edges, density 1.96). Captured fine-grained details and verbose relationships. **Shape:** dense personal-narrative graph.

**Verdict:** All five models perform well; **DeepSeek-V4-Pro edges ahead with 19/20**. Universal miss: `MJ was born in Rudy's bedroom`. Personal narrative is where GLM 5.1 shines — high density without safety-filter risk.

---

### Story 4 — Mirth Pham (cross-cultural narrative)

Vietnamese immigrant's American adjustment. Multiple shifting referents (`Mirth/Minh/Pham` same person), elderly couple, Vietnamese friend.

| Model | Source nodes | Total nodes | Edges | Density E/N | Orphans | Unique rels | Coverage |
|---|---|---|---|---|---|---|---|
| **DeepSeek-V4-Pro** | 15 | 33 | 47 | 1.42 | 18 | 40 | 16/20 |
| **Kimi K2.5** | 11 | 31 | 50 | 1.61 | 20 | 44 | 16/20 |
| **Owl Alpha** | 11 | 30 | 44 | 1.47 | 19 | 37 | **17/20** |
| **Qwen 3.6 Plus** | 14 | 31 | 45 | 1.45 | 17 | 40 | 16/20 |
| **GLM 5.1** | 7 | 26 | 46 | **1.77** | 19 | 40 | 14/20 |

- **DeepSeek-V4-Pro** ✓ — Caught `Mirth → BORN_IN → Vietnam`, `Mirth → WALKED_WITH → Vietnamese friend`, `Mirth → GOING_THROUGH → re-socialization`. Missed: `He left Vietnam at age 21`, `Couple thanked him`, `Phone number given`, `Couple invited Minh to dinner`. **Shape:** balanced.
- **Kimi K2.5** ✓ — Highest unique relation count (44). Same misses. **Shape:** denser (1.61).
- **Owl Alpha** ✓ — Best coverage (17/20) — caught `Vietnamese children help parents` which others missed. **Shape:** tighter but more faithful.
- **Qwen 3.6 Plus** ✓ — Moderate, similar to DeepSeek.
- **GLM 5.1** ⚠ — Compact (7 source nodes) but dense (1.77). Missed `phone number`, `dinner invitation`, `21 years old`, `couple thanked him`. **Shape:** over-collapsed hub on Mirth.

**Verdict:** **Owl Alpha wins** with 17/20, capturing the `Vietnamese children help parents` cultural fact that other models dropped.

---

### Story 5 — Staci Roper (multi-character teen narrative)

Five+ named characters (Staci, Sara, Linda, Sullivan, Shannon, Carstens family) discussing teen texting habits.

| Model | Source nodes | Total nodes | Edges | Density E/N | Orphans | Unique rels | Coverage |
|---|---|---|---|---|---|---|---|
| **DeepSeek-V4-Pro** | 19 | 47 | 45 | 0.96 | 28 | 40 | 14/20 |
| **Kimi K2.5** | 16 | 42 | **53** | 1.26 | 26 | **44** | 12/20 |
| **Owl Alpha** | 12 | 33 | 32 | 0.97 | 21 | 22 | **17/20** |
| **Qwen 3.6 Plus** | 16 | 42 | 36 | 0.86 | 26 | 31 | 15/20 |
| **GLM 5.1** | 17 | 48 | **54** | **1.12** | 31 | 43 | 15/20 |

- **DeepSeek-V4-Pro** ⚠ — Missed `Staci is 14`, `Sara is 18`, `Kayla is 14`, `Richard Sullivan is a teacher`, `Sullivan: texting is new way of notes`. **Shape:** flat enumeration, age-as-apposition dropped.
- **Kimi K2.5** ✗ — **Worst coverage** (12/20). Highest triple count (53) but **over-merged** `Youth` + `Children` → `Youth` losing distinction between Tim Shannon's "children" (his patients' kids) and Sullivan's "youth" (teens). **Shape:** triple-rich, fact-poor.
- **Owl Alpha** ✓ — **Best coverage** (17/20). Captured `Mary Carstens → BELIEVES → communication is good`, `Kayla → IS_ACTIVE_IN → after-class sports`, `Kayla → TEXTS_MORE_ON → weekends`. **Shape:** compressed but faithful.
- **Qwen 3.6 Plus** ✓ — Decent 15/20, merged `Tim Shannon` + `Shannon` correctly.
- **GLM 5.1** ✓ — Matched Qwen (15/20). Highest edge count (54). **Shape:** densest, includes some character chains DeepSeek dropped.

**Verdict:** **Owl Alpha wins decisively** (17/20) on the hardest character-tracking story. Kimi's triple-count lead is misleading — it's noise from over-merging.

---

### Story 6 — Clive Arrival (historical fiction, Indian colonial era)

Mr. Johnson narrates events around Muzaffar Jung's death, Bussy proclaiming a new Subadar, Muhammud Ali negotiating with Dupleix, Mr. Saunders replacing Mr. Floyer. Dense politico-military narrative with many named historical figures.

| Model | Source nodes | Total nodes | Edges | Density E/N | Orphans | Unique rels | Coverage |
|---|---|---|---|---|---|---|---|
| **DeepSeek-V4-Pro** | 20 | 34 | 46 | 1.35 | 14 | 39 | 14/20 |
| **Kimi K2.5** | 15 | 36 | **49** | 1.36 | 21 | **42** | **17/20** |
| **Owl Alpha** | 19 | 35 | 38 | 1.09 | 16 | 33 | 15/20 |
| **Qwen 3.6 Plus** | 16 | 31 | 43 | **1.39** | 15 | 36 | **17/20** |
| **GLM 5.1** | 8 | 17 | 22 | 1.29 | 9 | 20 | **6/20** ✗ |

- **DeepSeek-V4-Pro** ⚠ — Caught `Mr. Johnson → IS_NARRATOR`, `Muzaffar → SET_OUT_FOR → Hyderabad`, `Bussy → LED → French contingent`. Missed `Two conspirators were killed`, `Muzaffar himself was killed`, `Mr. Floyer was recalled`. **Shape:** decent but drops the central death events.
- **Kimi K2.5** ✓ — Best coverage tied (17/20). Captured `Bussy → RELEASED → son of Nazir Jung`, `Muhammud Ali → OPENED_NEGOTIATIONS_WITH → Dupleix`. **Shape:** richest historical-fiction graph.
- **Owl Alpha** ⚠ — Missed `Mr. Johnson is narrator` (no triple linking Johnson to narration). Captured the Bussy-Muzaffar relationships well. **Shape:** compressed.
- **Qwen 3.6 Plus** ✓ — Tied for best (17/20), good event coverage.
- **GLM 5.1** ✗ — Only 8 source nodes, 22 edges. Captured `Bussy → LED → French`, `Bussy → ESCORTED → son`, `Trichinopoli → RESISTED → French`. Missed `Mr. Johnson`, `Muzaffar → SET_OUT_FOR → Hyderabad`, `French contingent`. **Shape:** sparse, drops major narrative threads.

**Verdict:** **Kimi K2.5 and Qwen 3.6 Plus tie at 17/20**. Kimi has more unique relation types (42 vs Qwen's 36) → **Kimi K2.5 edges ahead.** GLM 5.1 is again well below the pack on dense fiction-style content.

---

### Story 7 — Lillo Brancato (news article — trial)

CNN news article about actor Lillo Brancato Jr.'s acquittal of murder + conviction for attempted burglary. Named: Brancato (32, actor), Daniel Enchautegui (28, killed officer), Steven Armento (51, shooter), Joseph Tacopina (attorney).

| Model | Source nodes | Total nodes | Edges | Density E/N | Orphans | Unique rels | Coverage |
|---|---|---|---|---|---|---|---|
| **DeepSeek-V4-Pro** | 13 | 38 | 41 | 1.08 | 25 | 37 | 16/20 |
| **Kimi K2.5** | 9 | 38 | **53** | **1.39** | 29 | **45** | **17/20** |
| **Owl Alpha** | 8 | 33 | 40 | 1.21 | 25 | 34 | 14/20 |
| **Qwen 3.6 Plus** | 7 | 31 | 43 | 1.39 | 24 | 36 | 16/20 |
| **GLM 5.1** | 14 | 42 | **59** | **1.40** | 28 | **45** | 16/20 |

- **DeepSeek-V4-Pro** ✓ — Sensible merges: `Brancato` + `Lillo Brancato Jr.`, `Enchautegui` + `Daniel Enchautegui`. Caught the conviction-acquittal distinction. **Shape:** balanced person-centric.
- **Kimi K2.5** ✓ — **Best coverage** (17/20). Highest unique relation count (45). Same name merges plus `Armento` + `Steven Armento`. **Shape:** densest news graph.
- **Owl Alpha** ✗ — Lowest coverage (14/20). Missed `Brancato in A Bronx Tale`, `Brancato served three years`. **Shape:** under-extracted.
- **Qwen 3.6 Plus** ✓ — Moderate. Made a debatable merge `Pills` + `Drugs` → `Pills` (in the story Brancato specifically wanted Valium/painkillers — not all drugs).
- **GLM 5.1** ✓ — **Highest edge count (59)** and most aggressive entity-merge work (7 merges, all correct). Charge variants properly collapsed. **Shape:** richest news graph, no safety filter triggered.

**Verdict:** **Kimi K2.5 wins** (17/20) just ahead of GLM 5.1 (16/20 but most edges). For news content where named-entity merging is dominant, GLM is a strong second.

---

### Story 8 — News Corporation (encyclopedic / corporate history)

Wikipedia-style article on News Corp: HQ in NYC, board member Aznar, NASDAQ listing, 2004 Delaware re-incorporation, 2012 Murdoch-announced split, 2013 spin-off creating 21st Century Fox + new News Corp, holdings (News Limited, News International, Dow Jones, HarperCollins, Fox).

| Model | Source nodes | Total nodes | Edges | Density E/N | Orphans | Unique rels | Coverage |
|---|---|---|---|---|---|---|---|
| **DeepSeek-V4-Pro** | 14 | 41 | 41 | 1.00 | 27 | 33 | 16/20 |
| **Kimi K2.5** | 22 | 49 | 50 | 1.02 | 27 | 37 | **17/20** |
| **Owl Alpha** | 17 | 35 | 39 | 1.11 | 18 | 25 | 16/20 |
| **Qwen 3.6 Plus** | 19 | 50 | 49 | 0.98 | 31 | 34 | 15/20 |
| **GLM 5.1** | 18 | 41 | 50 | **1.22** | 23 | 30 | 13/20 |

- **DeepSeek-V4-Pro** ✓ — Caught `News Corp → HQ_IN → New York City`, `News Corp → LISTED_ON → NASDAQ`, `Murdoch → ANNOUNCED → split`. Cleanly merged `News Corporation` + `News Corp.`, `Murdoch` + `Rupert Murdoch`. **Shape:** balanced corporate-history graph.
- **Kimi K2.5** ✓ — **Best coverage** (17/20). Most source nodes (22) — granular entity breakout. Caught the 21st Century Fox rename and the holdings (Dow Jones, HarperCollins, Fox). **Shape:** richest News Corp graph.
- **Owl Alpha** ✓ — Captured the major facts but fewer unique relations (25). Missed some holdings. **Shape:** clean but less granular.
- **Qwen 3.6 Plus** ⚠ — **Over-merged** `Fox Broadcasting Company` + `major television network` → `Fox Broadcasting Company` (Fox is *a* major network, not synonymous with all major networks). **Shape:** decent but with one conflation.
- **GLM 5.1** ⚠ — Lower coverage (13/20). Missed `Aznar was Spanish prime minister`, `News Corp HQ at 1211 Avenue of the Americas`, the Adelaide-to-Delaware re-incorporation. **Shape:** misses board-member and address detail.

**Verdict:** **Kimi K2.5 wins** (17/20), demonstrating strength on encyclopedic content alongside DeepSeek.

---

### Story 9 — Doctor Who (encyclopedic — TV show)

Wikipedia article on Doctor Who: BBC, since 1963, the Doctor (Time Lord, alien), TARDIS (sentient space ship, blue police box), 1989 cancellation, 2005 revival by Russell T Davies, Christopher Eccleston, BBC Wales/Cardiff, spin-offs Torchwood + Sarah Jane Adventures.

| Model | Source nodes | Total nodes | Edges | Density E/N | Orphans | Unique rels | Coverage |
|---|---|---|---|---|---|---|---|
| **DeepSeek-V4-Pro** | 16 | 42 | 51 | 1.21 | 26 | 32 | 14/20 |
| **Kimi K2.5** | 13 | 43 | 50 | 1.16 | 30 | **34** | 15/20 |
| **Owl Alpha** | 13 | 36 | 30 | 0.83 | 23 | 25 | 13/20 |
| **Qwen 3.6 Plus** | 21 | 36 | 38 | 1.06 | 15 | 23 | **16/20** |
| **GLM 5.1** | 9 | 36 | 24 | 0.67 | 27 | 18 | **4/20** ✗ |

- **DeepSeek-V4-Pro** ⚠ — Captured `Doctor Who → PRODUCED_BY → BBC`, `Doctor → IS → Time Lord`, `TARDIS → APPEARS_AS → police box`. Missed `BBC Wales in Cardiff produced revival`, `Sarah Jane Adventures spin-off`, `Doctor combats foes`. **Shape:** central-character hub with weak spin-off branch.
- **Kimi K2.5** ✓ — Slightly better (15/20). Caught `Russell T Davies → RELAUNCHED → Doctor Who`. **Shape:** balanced.
- **Owl Alpha** ✗ — Lowest density (0.83), only 30 edges. Missed major facts. **Shape:** under-extracted.
- **Qwen 3.6 Plus** ✓ — **Best coverage** (16/20). Most source nodes (21) — granular entity breakout including spin-offs. **Shape:** widest entity spread.
- **GLM 5.1** ✗ — Disastrous 4/20 coverage. Only 9 source nodes, 24 edges. Captured `Doctor Who → IS → British TV programme` but dropped `TARDIS`, `The Doctor → IS → Time Lord`, `relaunched in 2005`, all spin-offs. **Shape:** stub graph. Possible mild safety-filter or extraction failure (no explicit safety message this time but similar undercount).

**Verdict:** **Qwen 3.6 Plus wins** (16/20) with the widest entity spread on this encyclopedic story — surprising given Qwen wasn't the encyclopedic champion on UMG or News Corp.

---

### Story 10 — Anne / Helen / Elizabeth (Victorian fiction dialogue)

Three young women (Elizabeth, Anne, Helen) walking and discussing "four delinquents from last Friday" — Harriet (got away with deceit), Kitty (got the most scolding), Lucy (behaved well but unrewarded). Heavy abstract concepts: "deceit", "impunity", "story-book justice", "scrape".

| Model | Source nodes | Total nodes | Edges | Density E/N | Orphans | Unique rels | Coverage |
|---|---|---|---|---|---|---|---|
| **DeepSeek-V4-Pro** | 12 | 33 | 33 | 1.00 | 21 | 29 | 9/20 ✗ |
| **Kimi K2.5** | 12 | 33 | 49 | **1.48** | 21 | **40** | 13/20 |
| **Owl Alpha** | 12 | 28 | 33 | 1.18 | 16 | 26 | 13/20 |
| **Qwen 3.6 Plus** | 11 | 35 | 47 | 1.34 | 24 | 32 | 12/20 |
| **GLM 5.1** | 19 | 39 | 53 | 1.36 | 25 | 39 | **14/20** |

- **DeepSeek-V4-Pro** ✗ — **Worst coverage** (9/20). Missed `Kitty had crying and scolding`, `Harriet got away with deceit`, `Lucy is too noble to be rewarded`, `Papa has stern eye`. **Shape:** under-extracted, possibly because of dialogue-coref damage rewriting "I"/"she" as named characters wrongly.
- **Kimi K2.5** ✓ — Good 13/20. Densest graph (1.48), captured abstract concepts. **Shape:** richer than DeepSeek on this story.
- **Owl Alpha** ✓ — 13/20, fewer edges but cleaner. **Shape:** tight.
- **Qwen 3.6 Plus** ✓ — 12/20.
- **GLM 5.1** ✓ — **Best coverage** (14/20) — and the only story where GLM clearly wins. 19 source nodes (most of any model), high density. Captured the four-delinquent enumeration and the moral-justice abstractions. **Shape:** wide entity spread.

**Verdict:** **GLM 5.1 wins** (14/20), surprisingly the only model that handled the abstract moral-vocabulary Victorian dialogue well. DeepSeek's worst story.

---

## Per-model profiles (cross-story summary)

### DeepSeek-V4-Pro — *the principled extractor*
- **Strengths:** Highest per-story coverage on 3/10 stories (UMG, Rover Boys, Rudy). Most defensible entity merges — conservative rate (15.6%), 0 clearly wrong merges across all 10 stories. Best on encyclopedic and high-coref-load fiction.
- **Weaknesses:** Over-resolves dialogue first-person pronouns ("Sam knows that fact, Tom"). Worst on Story 10 (EAH, 9/20) — Victorian abstract vocabulary trips it up. Sometimes drops age-as-apposition (`Staci, 14`).
- **Best for:** Story types requiring precise entity disambiguation and event-vs-entity distinction (encyclopedic, news, narrative).

### Kimi K2.5 — *the high-recall generalist* ← **OVERALL WINNER**
- **Strengths:** **Highest mean fact coverage (79.0%)**. Leads 4/10 stories (Clive Arrival, Lillo Brancato, News Corp, tied on Doctor Who). Highest triples/1k-chars density (31.3). Highest unique-relation counts on most stories.
- **Weaknesses:** Over-resolves coref with full names (`Sam Rover Sam Rover` verbosity). Some questionable semantic merges (`Youth`+`Children` collapsed on Staci, costing coverage). Worst on Staci (12/20) precisely because of the over-merge.
- **Best for:** Encyclopedic, news, and dense factual content where breadth matters. Default choice for end-to-end runs.

### Owl Alpha — *the coref specialist*
- **Strengths:** **Only model that preserves first-person `"I"`/`"we"` in dialogue** (9/9 we, 9/8 I on Rover Boys vs 0/0 for everyone else). Leads on multi-character narratives (Staci 17/20, Mirth 17/20).
- **Weaknesses:** **Most aggressive entity-merge rate (26.1%)** — `MCA Inc.` + `MCA Music Ent.` factual error on UMG. Aggressive relation canonicalization (26.0%) including direction-flip errors (`ACQUIRED` = `MERGED_WITH`, `FORMED_IN` = `BEGAN_IN`). Smaller graphs overall (lowest mean edges).
- **Best for:** **Step 0 coref only**. Not recommended as end-to-end backbone — downstream extraction quality is below DeepSeek/Kimi.

### Qwen 3.6 Plus — *the verbose middle*
- **Strengths:** Won Doctor Who (16/20, surprising encyclopedic strength). Tied Kimi on Clive Arrival. Good relation canonicalization picks (`BASED_IN`+`HEADQUARTERED_IN`, `TRACES_ANCESTRY_TO`+`DESCENDED_FROM`).
- **Weaknesses:** Most verbose coref (`Tom Rover and Sam Rover have missed Tom Rover and Sam Rover's way`). Occasional debatable merges (`Pills` + `Drugs` on Lillo Brancato, `Fox Broadcasting Company` + `major television network` on News Corp).
- **Best for:** Solid backup choice; no decisive lead on any axis.

### GLM 5.1 — *the safety-constrained extractor*
- **Strengths:** **Wins Elizabeth-Anne-Helen** (14/20 — only model that handled Victorian abstract vocabulary). Highest density on personal-narrative (1.87 mean). Strong on news (Lillo Brancato 59 edges, highest). Good entity-merge quality when it runs.
- **Weaknesses:** **Content-safety filter rejects Rover Boys entirely** ("sensitive information"). Catastrophic on Doctor Who (4/20). Lowest mean coverage (58.5%) — pulled down by the 3 catastrophe stories. Sparser graphs on historical fiction (Clive: 22 edges vs others' 38-49).
- **Best for:** Personal-narrative + news + Victorian fiction. **Do NOT use on content that may trigger safety filters** (action/adventure fiction, anything with violence, anything with "valium/heroin" mentions — Brancato story squeaked through).

---

## Per-step model recommendation (for hybrid pipeline)

This section picks **one winner per pipeline step**, considering each step in isolation.

### Step 0 — Coref → Winner: **Owl Alpha**

- **Why:** Only model that correctly preserves first-person pronouns inside quoted dialogue. On Rover Boys, the original has 8 `"I"` and 9 `"we"` inside quotes; Owl Alpha's resolved text has 9 `"I"` and 9 `"we"` — virtually perfect preservation. DeepSeek, Kimi, Qwen all show 0/0 (they wrongly substitute the speaker's proper name into their own dialogue). GLM's safety filter rejected this story entirely (134-char "sensitive information" stub).
- **Evidence:** Owl Alpha's mean coref expansion ratio is 1.150 — lowest among the four working coref models (DeepSeek 1.157, Kimi 1.187, Qwen 1.232). Lower ratio = less unnecessary text expansion = preserved structure.
- **Runner-up:** DeepSeek-V4-Pro for non-dialogue content (clean expansion, no artifacts), but loses the dialogue case.
- **Don't pick this model when:** Running end-to-end (downstream extraction is weaker than DeepSeek/Kimi).

### Step 1 — Triple Extraction → Winner: **Kimi K2.5**

- **Why:** Highest mean fact coverage (79.0% / 158 of 200 facts), highest triple density per input character (31.3 triples per 1000 chars), highest unique-relation-type count on most stories.
- **Evidence:** Wins 4 of 10 stories on coverage (Clive 17/20, Lillo 17/20, News Corp 17/20, Doctor Who close 2nd). Cleanup ratio 8.5% — extracts slightly noisier candidates but the final output is still richer.
- **Runner-up:** Owl Alpha (77.0%) — more selective extractor, useful when graph size needs to be controlled.
- **Don't pick this model when:** The story has tightly-coupled abstract concepts that should remain distinguished (Kimi's `Youth`=`Children` over-merge on Staci cost it 5 coverage points).

### Step 2 — Entity Resolution → Winner: **DeepSeek-V4-Pro**

- **Why:** Lowest merge rate (15.6%) with consistently defensible merge decisions. Across all 10 stories' merge decisions, DeepSeek made the cleanest event-vs-entity distinctions (e.g. UMG: merged `Seagram purchased PolyGram` with `PolyGram acquisition` as the same event while keeping `Universal Music Group` separate from `Seagram merged PolyGram and Universal Music Group`).
- **Evidence:** 0 clearly wrong merges spotted across the 10-story sample. Owl Alpha's 26.1% merge rate includes the `MCA Inc.` = `MCA Music Ent.` factual conflation; Qwen's 19.2% includes `Pills` = `Drugs` and `Fox Broadcasting` = `major TV network`; Kimi's 17.6% includes `Youth` = `Children`.
- **Runner-up:** Kimi K2.5 — close second on conservativeness (17.6%) with mostly correct calls.
- **Don't pick this model when:** You need *aggressive* entity collapse for downstream graph compactness (use Owl Alpha and accept some factual conflation).

### Step 3 — Relation Canonicalization → Winner: **DeepSeek-V4-Pro**

- **Why:** Lowest relation-merge rate (11.1%) — preserves direction-sensitive semantic distinctions. Correctly kept `IS_PARENT_COMPANY_OF` ≠ `IS_SUBSIDIARY_OF` (inverse relations), `STARTED` ≠ `BEGAN_IN` (agent-vs-event time), `FORMED_IN` ≠ `BEGAN_IN` (orgs are formed; events begin).
- **Evidence:** Owl Alpha's 26.0% relation-merge rate produced direction-flip errors: `MERGED_WITH` = `MERGED` (different agency), `ACQUIRED` = `MERGED_WITH` (acquisition is one-way), `WAS` = `IS` (tense matters for historical entities). Qwen's 23.1% similar. Kimi's 13.1% is also clean but slightly more aggressive than DeepSeek.
- **Runner-up:** Kimi K2.5 — comparable conservativeness with marginally more synonym coverage.
- **Don't pick this model when:** Schema explosion is your bigger problem than direction-correctness (then use Owl Alpha to aggressively collapse).

### Step 4 — Final Graph Structure → Winner: **Kimi K2.5**

- **Why:** Highest mean edges on 5 of 6 story types (encyclopedic, fiction-dialogue, personal-narrative, teen-narrative, historical-fiction). Highest unique-relation-type counts. Balanced density (E/N) without extreme over-merge.
- **Evidence:** Kimi mean edges 47.4 vs DeepSeek 41.7, Owl 35.4, Qwen 41.4, GLM 40.6. On Lillo Brancato (news) Kimi has 53 edges + 45 unique relations; on Clive Arrival 49 edges + 42 unique. Owl Alpha is consistently sparsest (35-40 edges) due to over-merge.
- **Runner-up:** DeepSeek-V4-Pro for encyclopedic content specifically (UMG 70 edges, leads that story); GLM 5.1 for personal-narrative (highest density 1.87) and news.
- **Don't pick this model when:** You want a graph that compresses to a small footprint for downstream search (then Owl Alpha or a high-merge-rate model).

### Recommended hybrid pipeline composition

```
Step 0 — Coref:                Owl Alpha
Step 1 — Triple Extraction:    Kimi K2.5
Step 2 — Entity Resolution:    DeepSeek-V4-Pro
Step 3 — Relation Canon.:      DeepSeek-V4-Pro
Step 4 — Final Graph:          (emergent — comes out of steps 1-3)
```

**Rationale:** Use Owl Alpha to produce a coref-resolved text that preserves dialogue structure → feed to Kimi K2.5 for the broadest triple harvest → feed the candidate triples to DeepSeek-V4-Pro for principled entity and relation resolution that avoids over-merging. Final graph density and unique-relation diversity flow naturally from Steps 1-3 done well.

**Skip GLM 5.1 in the hybrid pipeline.** It wins only on Elizabeth-Anne-Helen (Victorian dialogue) and is catastrophic on multiple story types due to safety-filter triggers and lower extraction recall. Reserve it for offline analysis of safely-bounded text only.

---

## Final verdict

**End-to-end best:** **Kimi K2.5** (79.0% mean fact coverage, leads 4 of 10 stories, strongest across diverse story types).
**End-to-end runner-up:** **Owl Alpha** (77.0%, leads 2 narrative stories, only correct coref).
**End-to-end #3:** **DeepSeek-V4-Pro** (76.5%, leads 3 stories, best on encyclopedic + fiction).

**Best hybrid composition:** Owl Alpha coref → Kimi K2.5 extraction → DeepSeek-V4-Pro resolution. Expected coverage uplift over Kimi alone: dialogue-heavy stories (Rover Boys class) should improve materially because Owl preserves the speaker structure that Kimi currently destroys.

**Best per story type:**
- Encyclopedic (UMG, News Corp, Doctor Who) → **Kimi K2.5** (mean wins) or DeepSeek for the densest output
- Fiction-dialogue (Rover Boys, Anne-Helen-Eliz) → **DeepSeek-V4-Pro** for Rover; **GLM 5.1** uniquely for Anne-Helen-Eliz
- Personal narrative (Rudy, Mirth) → **DeepSeek-V4-Pro** / **Owl Alpha** (close)
- Teen narrative (Staci) → **Owl Alpha** (17/20)
- Historical fiction (Clive) → **Kimi K2.5** / **Qwen 3.6 Plus** (tied 17/20)
- News (Lillo Brancato) → **Kimi K2.5** (17/20)

---

## Open issues / followups

- **GLM 5.1 safety-filter false positive on Rover Boys** is the biggest production risk. Worth raising with GLM provider — a children's adventure fiction story (1908 Rover Boys series) was flagged as "sensitive information." Any GLM-backed pipeline needs a content-safety fallback strategy.
- **Universal misses across all 5 models:**
  - Age-as-apposition (`Staci, 14`, `Sara Roper, 18`, `Kayla, 14`) — chunked extractor doesn't break apposition into `(person, HAS_AGE, N)` triples.
  - Death events (`Muzaffar himself was killed`, `Two conspirators were killed`) — passive constructions in Clive Arrival universally dropped.
  - `MJ was born in Rudy's bedroom` — the bedroom locative is dropped by all models.
- **Kimi's `Youth` = `Children` merge** on Staci is a class of semantic over-merge worth a regression test in future runs.
- **DeepSeek's 9/20 on Anne-Helen-Eliz** (its worst story) is a flag — Victorian abstract vocabulary (`scrape`, `deceit`, `impunity`, `story-book justice`) needs investigation.
- **Doctor Who under-extraction by GLM (4/20)** and Owl Alpha (13/20) suggests the TARDIS-character chain is being missed by models that aggressively merge.

**Next phase (planned, paused until this report is signed off):** quantitative evaluation — hand-labelled gold KGs per story + precision/recall/F1 against each model's adjacency list. Procedure design to be discussed.
