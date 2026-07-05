"""Render generated unambiguous dialogues as ordered transcripts.

The analogue of kg_pipeline's tree visualizations, but these dialogues are flat
(no clarification branches), so we render each one as a linear transcript:

    prior turns (U/A ...)  ->  QUERY  ->  ANSWER

with a header carrying flavor / difficulty / gold / validation, grouped by story.
Emits BOTH a plain-text file (per story + a combined ALL) and a single
self-contained HTML file that opens directly in a browser.

Run:
  python -m <pkg>.unabg_pipeline.visualize                 # all stories
  python -m <pkg>.unabg_pipeline.visualize --story-ids 3hw...,32a... --print
Outputs land in outputs_unabg/unamb_visualizations/:
  unamb_viz_<id>.txt   per story     unamb_viz_ALL.txt   combined text
  unamb_viz_ALL.html   combined, browser-openable
"""

import argparse
import html as _html
import sys
from collections import Counter
from typing import Any, Dict, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from ..shared.json_utils import load_json
from .config_unabg import DATASETS_DIR, VIZ_DIR, ensure_output_dirs

W = 78


# ── plain text ────────────────────────────────────────────────────────────────

def _wrap(label: str, text: str, indent: str) -> List[str]:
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
    lines: List[str] = ["+" + "-" * (W - 1)]
    lines.append(f"| [{index}] {rec.get('target_relation','?')}"
                 f"   ·   {rec.get('flavor','?')} / {rec.get('difficulty','?')}"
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
            lines += _wrap(f"{spk}: ", t.get("text", ""), "|     ")
    else:
        lines.append("|   PRIOR TURNS: (none)")
    lines.append("|")
    lines += _wrap("Q: ", rec.get("ambiguous_user_question", ""), "|   >> ")
    lines += _wrap("A: ", branch.get("final_answer", ""), "|   >> ")
    mark = "OK" if val.get("verdict") == "unambiguous" else "??"
    lines += _wrap(f"[{mark}] ", val.get("reason", "(not validated)"), "|   ")
    lines.append("+" + "-" * (W - 1))
    return "\n".join(lines)


def render_story(story_id: str, records: List[Dict[str, Any]]) -> str:
    header = ["=" * W, f"  STORY {story_id}   ({len(records)} dialogue(s))", "=" * W, ""]
    body = "\n\n".join(render_record(r, i + 1) for i, r in enumerate(records))
    return "\n".join(header) + "\n" + body + "\n"


# ── HTML ──────────────────────────────────────────────────────────────────────

def _html_record(rec: Dict[str, Any]) -> str:
    e = _html.escape
    branch = (rec.get("branches") or [{}])[0]
    gold = rec.get("gold", {})
    val = rec.get("validation", {})
    flavor = rec.get("flavor", "?")
    diff = rec.get("difficulty", "?")
    comp = rec.get("meta", {}).get("competing_subjects") or []
    prior_html = ""
    for t in (branch.get("prior_turns") or []):
        role = "user" if str(t.get("speaker", "")).lower() == "user" else "asst"
        who = "U" if role == "user" else "A"
        prior_html += (f"<div class='turn {role}'><span class='who'>{who}</span>"
                       f"{e(str(t.get('text','')))}</div>")
    if not prior_html:
        prior_html = "<div class='turn none'>(no prior turns)</div>"
    comp_html = (f"<span class='comp'>vs {e(', '.join(comp))}</span>") if comp else ""
    ok = val.get("verdict") == "unambiguous"
    return f"""<div class='card {flavor} {diff}'>
      <div class='hd'><span class='rel'>{e(rec.get('target_relation','?'))}</span>
        <span class='badge f-{flavor}'>{e(flavor)}</span>
        <span class='badge d-{diff}'>{e(diff)}</span>
        <span class='subj'>{e(rec.get('meta',{}).get('subject','?'))}</span>{comp_html}
        <span class='gold'>a1={e(gold.get('a1',''))} · a2={e(gold.get('a2',''))} · b1={e(gold.get('b1',''))}</span>
      </div>
      <div class='priors'>{prior_html}</div>
      <div class='qa'><div class='q'><b>Q</b> {e(rec.get('ambiguous_user_question',''))}</div>
        <div class='a'><b>A</b> {e(branch.get('final_answer',''))}</div></div>
      <div class='val {'ok' if ok else 'warn'}'>{e(val.get('reason','(not validated)'))}</div>
    </div>"""


def render_html(all_records: List[Dict[str, Any]], by_story: List) -> str:
    cells = Counter((r["flavor"], r["difficulty"]) for r in all_records)
    def c(f, d):
        return cells.get((f, d), 0)
    n = len(all_records)
    stories_html = ""
    for story_id, records in by_story:
        cards = "".join(_html_record(r) for r in records)
        stories_html += (f"<h2>{_html.escape(story_id)} "
                         f"<span class='n'>({len(records)})</span></h2>{cards}")
    return f"""<!doctype html><html><head><meta charset=utf-8>
<title>Un-abg dialogues — {n} unambiguous samples</title><style>
:root{{--bg:#f6f7f9;--card:#fff;--bd:#e3e6ec;--tx:#1a1a1a;--mut:#6b7280;--q:#2E5AAC;}}
@media(prefers-color-scheme:dark){{:root{{--bg:#14171c;--card:#1c2027;--bd:#2b3038;--tx:#e6e8eb;--mut:#9aa3af;--q:#7aa2e3;}}}}
body{{font-family:-apple-system,Segoe UI,Roboto,Arial;margin:24px;background:var(--bg);color:var(--tx)}}
h1{{font-size:20px}} h2{{font-size:14px;font-family:Consolas,monospace;color:var(--mut);margin:22px 0 8px;border-bottom:1px solid var(--bd);padding-bottom:4px}}
.n{{color:var(--mut);font-weight:400}}
.sum{{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:12px 16px;margin:12px 0}}
.grid{{border-collapse:collapse;margin-top:6px;font-size:13px}} .grid td,.grid th{{border:1px solid var(--bd);padding:4px 14px;text-align:center}} .grid th{{color:var(--mut)}}
.card{{background:var(--card);border:1px solid var(--bd);border-left-width:4px;border-radius:8px;padding:10px 14px;margin:9px 0}}
.card.context_resolved{{border-left-color:#a8556a}} .card.intrinsic{{border-left-color:#5b8a72}}
.hd{{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:6px}}
.rel{{font-weight:700;color:var(--q);font-family:Consolas,monospace}}
.badge{{font-size:11px;font-weight:700;padding:1px 7px;border-radius:9px}}
.f-intrinsic{{background:#e9f5ec;color:#2e7d4f}} .f-context_resolved{{background:#fbe9ee;color:#a8556a}}
.d-easy{{background:#eef2f8;color:#5a6472}} .d-hard{{background:#fdf0e0;color:#b07b3a}}
.subj{{font-weight:600}} .comp{{color:var(--mut);font-size:12px}}
.gold{{margin-left:auto;font-size:11px;color:var(--mut);font-family:Consolas,monospace}}
.priors{{margin:6px 0}} .turn{{font-size:13px;margin:2px 0;padding-left:4px}}
.turn .who{{display:inline-block;width:16px;font-weight:700;color:var(--mut)}}
.turn.asst{{color:var(--mut)}} .turn.none{{color:var(--mut);font-style:italic}}
.qa{{margin:8px 0;padding:8px 10px;background:rgba(46,90,172,.06);border-radius:6px}}
.qa .q{{font-weight:600}} .qa .a{{margin-top:3px}} .qa b{{color:var(--q);margin-right:4px}}
.val{{font-size:12px;color:var(--mut)}} .val.ok::before{{content:'✓ ';color:#2e7d4f}} .val.warn::before{{content:'? ';color:#b07b3a}}
</style></head><body>
<h1>Un-abg dialogues — {n} unambiguous samples</h1>
<div class='sum'>All gold A1 = <b>unambiguous</b>. Flavor × difficulty (2×2):
<table class='grid'><tr><th></th><th>easy</th><th>hard</th><th>total</th></tr>
<tr><th>intrinsic</th><td>{c('intrinsic','easy')}</td><td>{c('intrinsic','hard')}</td><td>{c('intrinsic','easy')+c('intrinsic','hard')}</td></tr>
<tr><th>context_resolved</th><td>{c('context_resolved','easy')}</td><td>{c('context_resolved','hard')}</td><td>{c('context_resolved','easy')+c('context_resolved','hard')}</td></tr>
<tr><th>total</th><td>{c('intrinsic','easy')+c('context_resolved','easy')}</td><td>{c('intrinsic','hard')+c('context_resolved','hard')}</td><td>{n}</td></tr></table>
<div style='font-size:12px;color:var(--mut);margin-top:6px'>green = intrinsic · pink = context-resolved (structurally ambiguous, resolved by priors) · <b>hard</b> = anaphoric query (a2=yes) · easy = names the subject (a2=no)</div></div>
{stories_html}
</body></html>"""


# ── main ──────────────────────────────────────────────────────────────────────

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

    combined_txt: List[str] = []
    by_story: List = []
    all_records: List[Dict[str, Any]] = []
    for f in files:
        story_id = f.stem.replace("unamb_dataset_", "")
        if wanted is not None and story_id not in wanted:
            continue
        records = load_json(f)
        if not isinstance(records, list) or not records:
            continue
        (VIZ_DIR / f"unamb_viz_{story_id}.txt").write_text(
            render_story(story_id, records), encoding="utf-8")
        combined_txt.append(render_story(story_id, records))
        by_story.append((story_id, records))
        all_records += records
        if args.do_print:
            print(combined_txt[-1])

    (VIZ_DIR / "unamb_viz_ALL.txt").write_text("\n\n".join(combined_txt), encoding="utf-8")
    (VIZ_DIR / "unamb_viz_ALL.html").write_text(render_html(all_records, by_story), encoding="utf-8")
    print(f"\nWrote {len(by_story)} story file(s) + unamb_viz_ALL.txt + unamb_viz_ALL.html "
          f"({len(all_records)} dialogues) → {VIZ_DIR}")


if __name__ == "__main__":
    main()
