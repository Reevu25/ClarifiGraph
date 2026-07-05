"""Output layout for the un-ambiguous pipeline — a separate root mirroring
kg_pipeline's `outputs/` structure, so the two corpora never collide on disk
and can be combined explicitly at the evaluation step.

Paths derive from the shared `config.PIPELINE_ROOT` so this works regardless of
where the repo is cloned. `outputs_unabg/` is git-ignored (like `outputs/`).
"""

from ..config import PIPELINE_ROOT

OUTPUTS_UNABG_DIR = PIPELINE_ROOT / "outputs_unabg"

STORIES_DIR = OUTPUTS_UNABG_DIR / "stories"
SELECTION_DIR = OUTPUTS_UNABG_DIR / "unamb_selection"          # Step 1' candidates
DATASETS_DIR = OUTPUTS_UNABG_DIR / "unamb_datasets"            # Step 2'/3' final records
VALIDATION_DIR = OUTPUTS_UNABG_DIR / "unamb_validation"        # Step 3' judge traces
VIZ_DIR = OUTPUTS_UNABG_DIR / "unamb_visualizations"          # ordered-dialogue transcripts
PIPELINE_LOGS_DIR = OUTPUTS_UNABG_DIR / "pipeline_logs"


def ensure_output_dirs() -> None:
    for directory in (
        STORIES_DIR,
        SELECTION_DIR,
        DATASETS_DIR,
        VALIDATION_DIR,
        VIZ_DIR,
        PIPELINE_LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
