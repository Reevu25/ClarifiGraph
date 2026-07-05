"""Render generated unambiguous dialogues as ordered transcripts.

The analogue of kg_pipeline's tree visualizations, but these dialogues are flat
(no clarification branches), so we render each one as a linear transcript:

    prior turns (U/A ...)  ->  QUERY  ->  ANSWER

with a header carrying flavor / difficulty / gold / validation, grouped by story.
Writes one file per story to outputs_unabg/unamb_visualizations/ plus a combined
ALL file, and (optionally) prints to the console.

Run:
  python -m <pkg>.unabg_pipeline.visualize                 # all stories
  python -m <pkg>.unabg_pipeline.visualize --story-ids 3hw...,32a... --print
"""

import argparse
import io
import sys
from pathlib import Path
from typing import Any, Dict, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from ..shared.json_utils import load_json
from .config_unabg import DATASETS_DIR, VIZ_DIR, ensure_output_dirs

W = 78


def _wrap(label: str, text: str, indent: str) -> List[str]:
    """Simple width-aware wrap so long turns stay readable in a text file."""
    text = str(text or "")
    prefix = f"{indent}{label}"
    avail = max(20, W - len(prefix))
    words, lines, cur = text.split(), [], ""
    for word in words:
        if len(cur) + len(word) + 1 > avail:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        lines.append(cur)
    if not lines:
        lines = [""]
    out = [f"{prefix}{lines[0]}"]
    pad = " " * len(prefix)
    out += [f"{pad}{ln}" for ln in lines[1:]]
    return out


def render_record(rec: Dict[str, Any], index: int) -> str:
    branch = (rec.get("branches") or [{}])[0]
    priors = branch.get("prior_turns") or []
    gold = rec.get("gold", {})
    val = rec.get("validation", {})
    flavor = rec.get("flavor", "?")
    diff = rec.get("difficulty", "?")

    lines: List[str] = []
    lines.append("+" + "-" * (W - 1))
    lines.append(f"| [{index}] {rec.get('target_relation','?')}"
                 f"   ·   {flavor} / {diff}"
                 f"   ·   subject: {rec.get('meta',{}).get('subject','?')}")
    comp = rec.get("meta", {}).get("competing_subjects") or []
    if comp:
        lines.append(f"|      competes with: {', '.join(comp)}")
    lines.append(f"|      gold: a1={gold.get('a1')}  a2={gold.get('a2')}  b1={gold.get('b1')}")
    lines.append("|")
    if priors:
        lines.append("|   PRIOR TURNS")
        for t in priors:
            spk = "U" if str(t.get("speaker", "")).lower() == "user" else "A"
            for ln in _wrap(f"{spk}: ", t.get("text", ""), "|     "):
                lines.append(ln)
    else:
        lines.append("|   PRIOR TURNS: (none)")
    lines.append("|")
    for ln in _wrap("Q: ", rec.get("ambiguous_user_question", ""), "|   >> "):
        lines.append(ln)
    for ln in _wrap("A: ", branch.get("final_answer", ""), "|   >> "):
        lines.append(ln)
    mark = "OK" if val.get("verdict") == "unambiguous" else "??"
    for ln in _wrap(f"[{mark}] ", val.get("reason", "(not validated)"), "|   "):
        lines.append(ln)
    lines.append("+" + "-" * (W - 1))
    return "\n".join(lines)


def render_story(story_id: str, records: List[Dict[str, Any]]) -> str:
    header = [
        "=" * W,
        f"  STORY {story_id}   ({len(records)} dialogue(s))",
        "=" * W,
        "",
    ]
    body = "\n\n".join(render_record(r, i + 1) for i, r in enumerate(records))
    return "\n".join(header) + "\n" + body + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Visualize unambiguous dialogues in order.")
    ap.add_argument("--story-ids", type=str, default=None, help="comma-separated (default: all)")
    ap.add_argument("--print", dest="do_print", action="store_true", help="also print to console")
    args = ap.parse_args()

    ensure_output_dirs()
    wanted = set(s.strip() for s in args.story_ids.split(",")) if args.story_ids else None

    files = sorted(DATASETS_DIR.glob("unamb_dataset_*.json"))
    if not files:
        print(f"No datasets in {DATASETS_DIR} — run the generator first.")
        return

    combined: List[str] = []
    n_stories = n_records = 0
    for f in files:
        story_id = f.stem.replace("unamb_dataset_", "")
        if wanted is not None and story_id not in wanted:
            continue
        records = load_json(f)
        if not isinstance(records, list) or not records:
            continue
        text = render_story(story_id, records)
        (VIZ_DIR / f"unamb_viz_{story_id}.txt").write_text(text, encoding="utf-8")
        combined.append(text)
        n_stories += 1
        n_records += len(records)
        if args.do_print:
            print(text)

    all_path = VIZ_DIR / "unamb_viz_ALL.txt"
    all_path.write_text("\n\n".join(combined), encoding="utf-8")
    print(f"\nWrote {n_stories} story file(s) + {all_path.name} "
          f"({n_records} dialogues) → {VIZ_DIR}")


if __name__ == "__main__":
    main()
