"""Un-abg-dialogueGen orchestrator — generate UNAMBIGUOUS multi-turn dialogues.

The complement of run_kg_pipeline_v2.py: instead of detecting ambiguous
(multi-source) relations and building clarification trees, it selects relations
that yield a single-referent question and generates a direct-answer dialogue,
in two flavors (intrinsic / context-resolved) across a difficulty gradient.

Three stages per candidate:
  1'  select    — sources_per_relation → intrinsic / context-resolved candidates
  2'  generate  — pinning prior turns + query (easy/hard) + direct answer
  3'  validate  — genuine-unambiguity judge (strict: drop on doubt)

Backend chain (Gemini → GROQ → OpenRouter) and credential resolution are reused
verbatim from run_kg_pipeline_v2. Output mirrors the collapsed-dataset schema
(`ambiguous: false`) under outputs_unabg/, with `flavor`/`difficulty`/`gold`.

Run (from the repo's parent dir, package = the repo folder name):
  python -m <pkg>.run_unabg_pipeline --story-ids 3hwr... --max-samples 50 --intrinsic-ratio 0.5
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from .config import DEFAULT_COQA_PATH, DEFAULT_GEMINI_FLASH_MODEL, PIPELINE_ROOT
from .shared.data_loader import get_coqa_record_for_story_id, load_coqa_entries
from .shared.env_utils_v2 import (
    resolve_gemini_api_key,
    resolve_groq_api_keys,
    resolve_groq_model_candidates,
    resolve_openrouter_api_keys,
    resolve_openrouter_model_candidates,
)
from .shared.json_utils import load_json, save_json
from .run_kg_pipeline_v2 import _build_client

from .unabg_pipeline.config_unabg import (
    DATASETS_DIR,
    SELECTION_DIR,
    STORIES_DIR,
    PIPELINE_LOGS_DIR,
    ensure_output_dirs,
)
from .unabg_pipeline.step1_unamb_selection import select_candidates, Candidate
from .unabg_pipeline.step2_dialogue_generation import generate_dialogue_record
from .unabg_pipeline.step3_validation import validate_record

DEFAULT_GRAPH_PATH = PIPELINE_ROOT / "Abg-CoQA-Final_Qwen_3.7_Max" / "coqa_abg_kg.json"


# ── idempotency ───────────────────────────────────────────────────────────────

def _story_done(story_id: str) -> bool:
    path = DATASETS_DIR / f"unamb_dataset_{story_id}.json"
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(data, list):
        return False
    for rec in data:
        if not isinstance(rec, dict) or rec.get("ambiguous") is not False:
            return False
        if "gold" not in rec or "flavor" not in rec or "difficulty" not in rec:
            return False
    return True


# ── per-story generation with ratio + difficulty mix + backfill ───────────────

def _split_pools(candidates: List[Candidate]) -> Tuple[List[Candidate], List[Candidate]]:
    intrinsic = [c for c in candidates if c.flavor == "intrinsic"]
    context = [c for c in candidates if c.flavor == "context_resolved"]
    return intrinsic, context


def _plan_flavors(n: int, intrinsic_ratio: float, n_intrinsic: int, n_context: int) -> List[str]:
    """Decide the flavor for each of ``n`` slots, honoring the ratio but
    backfilling from whichever pool has supply (so the total is still met)."""
    want_i = min(n_intrinsic, round(n * intrinsic_ratio))
    want_c = min(n_context, n - want_i)
    want_i = min(n_intrinsic, n - want_c)          # backfill intrinsic if context short
    plan = ["intrinsic"] * want_i + ["context_resolved"] * want_c
    return plan[:n]


def _difficulty_for(story_index: int, slot: int, mode: str) -> str:
    """Difficulty for a slot, DECOUPLED from flavor.

    Flavor is tied to the within-story slot (slot 0 = intrinsic, slot 1 =
    context), so if difficulty also keyed on slot alone the two would be
    perfectly correlated (every intrinsic → hard, every context → easy) and the
    adversarial cell (context/hard) would never appear. Keying on
    ``(story_index + slot)`` flips the pairing every story, so across the corpus
    all four (flavor × difficulty) cells fill roughly equally.
    """
    if mode in ("easy", "hard"):
        return mode
    return "hard" if (story_index + slot) % 2 == 0 else "easy"


def generate_for_story(
    llm_client: Any,
    story_id: str,
    story_index: int,
    story_text: str,
    story_graph: Dict[str, Any],
    flavor: str,
    intrinsic_ratio: float,
    difficulty_mode: str,
    target_n: int,
    prior_turns_k: int,
    log,
    stats: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Generate up to ``target_n`` validated unambiguous records for one story."""
    candidates = select_candidates(story_id, story_graph, flavor)
    intrinsic, context = _split_pools(candidates)
    save_json(
        [c.__dict__ for c in candidates], SELECTION_DIR / f"unamb_selection_{story_id}.json"
    )
    log(f"      [1'] candidates: {len(intrinsic)} intrinsic, {len(context)} context-resolved")

    plan = _plan_flavors(target_n, intrinsic_ratio, len(intrinsic), len(context))
    pools = {"intrinsic": list(intrinsic), "context_resolved": list(context)}

    kept: List[Dict[str, Any]] = []
    for slot, fl in enumerate(plan):
        difficulty = _difficulty_for(story_index, slot, difficulty_mode)
        # Try candidates from this flavor's pool, backfilling on drop / None.
        made = False
        pool = pools[fl]
        while pool:
            cand = pool.pop(0)
            record = generate_dialogue_record(
                llm_client, story_text, story_graph, cand, difficulty, prior_turns_k
            )
            if record is None:
                stats["skipped_no_context"] = stats.get("skipped_no_context", 0) + 1
                continue
            keep, reason = validate_record(llm_client, story_text, record)
            if keep:
                kept.append(record)
                stats["validated"] = stats.get("validated", 0) + 1
                log(f"      [2'/3'] KEEP {fl}/{difficulty} '{cand.relation}' → {cand.subject}")
                made = True
                break
            stats["dropped"] = stats.get("dropped", 0) + 1
            log(f"      [3'] DROP {fl}/{difficulty} '{cand.relation}': {reason}")
        if not made and pools[fl] == [] and fl == "intrinsic" and pools["context_resolved"]:
            # intrinsic exhausted — let the next slots draw from context via re-plan
            pass
    return kept


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate unambiguous multi-turn dialogues (Un-abg-dialogueGen)."
    )
    ap.add_argument("--graph", type=str, default=str(DEFAULT_GRAPH_PATH))
    ap.add_argument("--story-ids", type=str, default=None, help="Comma-separated (default: all)")
    ap.add_argument("--coqa-path", type=Path, default=DEFAULT_COQA_PATH)
    ap.add_argument("--prior-turns", type=int, default=2, help="K prior turns (default 2)")

    # generation dials
    ap.add_argument("--dialogues-per-story", type=int, default=2, help="target per story (>=2)")
    ap.add_argument("--max-samples", type=int, default=None, help="global cap on total records")
    ap.add_argument("--flavor", choices=["intrinsic", "context", "both"], default="both")
    ap.add_argument("--intrinsic-ratio", type=float, default=0.5,
                    help="target intrinsic share when --flavor both (0..1); backfills")
    ap.add_argument("--difficulty", choices=["easy", "hard", "mix"], default="mix")

    # backend (reuses run_kg_pipeline_v2._build_client)
    ap.add_argument("--gemini-api-key", type=str, default=None)
    ap.add_argument("--model-flash", type=str, default=DEFAULT_GEMINI_FLASH_MODEL)
    ap.add_argument("--groq-api-key", type=str, default=None)
    ap.add_argument("--groq-model", type=str, default=None)
    ap.add_argument("--openrouter-api-key", type=str, default=None)
    ap.add_argument("--openrouter-model", type=str, default=None)
    ap.add_argument("--openrouter-provider", type=str, default=None)
    ap.add_argument("--model", type=str, default=None, help="shorthand: openrouter/<model-id>")
    ap.add_argument("--dotenv-path", type=str, default=None)
    args = ap.parse_args()

    if args.model is not None:
        if args.model.startswith("openrouter/"):
            args.openrouter_model = args.model[len("openrouter/"):]
            args._openrouter_from_model_flag = True
        else:
            ap.error(f"--model '{args.model}' unsupported; use openrouter/<model-id>")
    else:
        args._openrouter_from_model_flag = False

    ensure_output_dirs()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = PIPELINE_LOGS_DIR / f"unabg_pipeline_{timestamp}.txt"
    summary_path = PIPELINE_LOGS_DIR / f"unabg_pipeline_summary_{timestamp}.json"
    log_file = open(log_path, "w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    graph_path = Path(args.graph).resolve()
    log("=" * 70)
    log("  UN-ABG DIALOGUE GENERATOR STARTED")
    log(f"  Time  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  Graph : {graph_path}")
    log(f"  Flavor={args.flavor} intrinsic_ratio={args.intrinsic_ratio} "
        f"difficulty={args.difficulty} per_story={args.dialogues_per_story} "
        f"max_samples={args.max_samples} K={args.prior_turns}")
    log("=" * 70)

    if not graph_path.exists():
        log(f"[ERROR] Graph not found: {graph_path}")
        log_file.close()
        sys.exit(1)

    graph_data = load_json(graph_path)
    all_ids = list(graph_data.keys())
    if args.story_ids:
        requested = [s.strip() for s in args.story_ids.split(",")]
        story_ids = [s for s in requested if s in all_ids]
        missing = [s for s in requested if s not in all_ids]
        if missing:
            log(f"[WARN] not in graph: {missing}")
    else:
        story_ids = all_ids
    log(f"\nStories to process ({len(story_ids)})\n")

    # credentials + client
    gemini_api_key = None
    try:
        gemini_api_key = resolve_gemini_api_key(args.gemini_api_key, args.dotenv_path)
    except ValueError:
        pass
    groq_keys, groq_models = [], []
    try:
        groq_keys = resolve_groq_api_keys(args.groq_api_key, args.dotenv_path)
        groq_models = resolve_groq_model_candidates(args.groq_model, args.dotenv_path)
    except ValueError:
        pass
    or_keys, or_models = [], []
    try:
        or_keys = resolve_openrouter_api_keys(args.openrouter_api_key, args.dotenv_path)
        or_models = resolve_openrouter_model_candidates(args.openrouter_model, args.dotenv_path)
    except ValueError:
        pass
    or_providers = [p.strip() for p in (args.openrouter_provider or "").split(",") if p.strip()]
    or_explicit = bool(args.openrouter_api_key) or args._openrouter_from_model_flag or bool(or_providers)

    llm_client = _build_client(
        gemini_api_key=gemini_api_key,
        gemini_model_name=args.model_flash,
        groq_api_keys=groq_keys,
        groq_models=groq_models,
        openrouter_api_keys=or_keys,
        openrouter_models=or_models,
        verbose=True,
        openrouter_explicit=or_explicit,
        openrouter_providers=or_providers,
    )

    coqa_entries = load_coqa_entries(args.coqa_path)
    summary: Dict[str, Any] = {}
    total_records = 0
    start = time.time()

    for idx, story_id in enumerate(story_ids, start=1):
        log("\n" + "-" * 70)
        log(f"  STORY {idx}/{len(story_ids)}  ->  {story_id}")
        log("-" * 70)

        if args.max_samples is not None and total_records >= args.max_samples:
            log("  [STOP] global --max-samples reached")
            break

        if _story_done(story_id):
            existing = load_json(DATASETS_DIR / f"unamb_dataset_{story_id}.json")
            n = len(existing) if isinstance(existing, list) else 0
            total_records += n
            summary[story_id] = {"status": "skipped-existing", "records": n}
            log(f"  [SKIP] already generated ({n} records)")
            continue

        try:
            record = get_coqa_record_for_story_id(str(story_id), coqa_entries, one_based=False)
            story_text = str(record.get("story", ""))
            STORIES_DIR.mkdir(parents=True, exist_ok=True)
            (STORIES_DIR / f"story_{story_id}.txt").write_text(story_text, encoding="utf-8")
        except Exception as exc:
            summary[story_id] = {"status": "story-load-failed", "error": str(exc)}
            log(f"  [WARN] story load failed: {exc}")
            continue

        target_n = max(2, args.dialogues_per_story)
        if args.max_samples is not None:
            target_n = min(target_n, args.max_samples - total_records)

        stats: Dict[str, Any] = {}
        records = generate_for_story(
            llm_client=llm_client,
            story_id=story_id,
            story_index=idx,
            story_text=story_text,
            story_graph=graph_data[story_id],
            flavor=args.flavor,
            intrinsic_ratio=args.intrinsic_ratio,
            difficulty_mode=args.difficulty,
            target_n=target_n,
            prior_turns_k=args.prior_turns,
            log=log,
            stats=stats,
        )
        save_json(records, DATASETS_DIR / f"unamb_dataset_{story_id}.json")
        total_records += len(records)
        by_flavor = {"intrinsic": 0, "context_resolved": 0}
        by_diff = {"easy": 0, "hard": 0}
        for r in records:
            by_flavor[r["flavor"]] = by_flavor.get(r["flavor"], 0) + 1
            by_diff[r["difficulty"]] = by_diff.get(r["difficulty"], 0) + 1
        summary[story_id] = {
            "status": "ok", "records": len(records),
            "by_flavor": by_flavor, "by_difficulty": by_diff, "stats": stats,
        }
        log(f"  [OK] {len(records)} records — flavor {by_flavor}, difficulty {by_diff}")

    save_json(summary, summary_path)
    elapsed = time.time() - start
    tot_flavor = {"intrinsic": 0, "context_resolved": 0}
    tot_diff = {"easy": 0, "hard": 0}
    for v in summary.values():
        for k, n in (v.get("by_flavor") or {}).items():
            tot_flavor[k] = tot_flavor.get(k, 0) + n
        for k, n in (v.get("by_difficulty") or {}).items():
            tot_diff[k] = tot_diff.get(k, 0) + n

    log("\n" + "=" * 70)
    log("  UN-ABG GENERATOR COMPLETE")
    log(f"  Total records : {total_records}")
    log(f"  By flavor     : {tot_flavor}")
    log(f"  By difficulty : {tot_diff}")
    log(f"  Time          : {elapsed:.1f}s")
    log(f"  Datasets      : {DATASETS_DIR}")
    log(f"  Summary       : {summary_path}")
    log("=" * 70)
    log_file.close()


if __name__ == "__main__":
    main()
