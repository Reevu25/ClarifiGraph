# docs/

Documentation for the pipeline in `src/`. Evaluation has its own docs under `evaluation/`.

| File | What it is |
|---|---|
| `README.md` | This file. |
| `overview.md` | **Start here.** How to run the whole pipeline (runner options, examples, notes) and how the two stages connect. |
| `kg_extraction.md` | Stage 1: every option, notes, and how each step works. |
| `dialogue_generation.md` | Stage 2: every option, notes, and how each step works. |
| `assets/` | Figures. Used in the root `README.md`: the wordmark (light and dark) and the pipeline diagram (hand-made SVG), the graph-to-dialogue diagram, and three result charts. Used in `kg_extraction.md`: `kg_example.png`, the knowledge graph of the Ann Arbor example story (`3mrnmeiqw56412sizp4x2hhph8pldd`); `make_figures.py` does not make it. |
| `assets/make_figures.py` | Regenerates `kg_to_dialogue.svg` and the three result charts (`phase1_*.svg`, `phase2_detection.svg`); the charts read the committed evaluation results. Standard library only: `python docs/assets/make_figures.py`. |
