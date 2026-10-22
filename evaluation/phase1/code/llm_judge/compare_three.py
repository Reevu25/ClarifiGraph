#!/usr/bin/env python3
"""Three-way side-by-side viewer: subham | reevu | LLM-judge, joined on sample_id.
Shows the judged criteria (a1, a2, b1, c1a, c3), highlights any cell that differs
from the others, and renders the judge's per-criterion rationale + notes. Dialogue
(story/priors/query/clarification/branches) is sourced from tasks.json.

Usage:
  python compare_three.py [judge.json subham.json reevu.json tasks.json out.html]
Defaults (relative to this file): results/llm_judge/judge-labels.json,
data/human_annotation/{subham,reevu}-labels.json, data/task_setup/tasks.json
-> results/llm_judge/comparison_three.html
"""
import json, sys, os, html
from collections import Counter

PHASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

CRIT = ["a1", "a2", "b1", "c1a", "c3"]                 # judged criteria only
REASON = {c: f"{c}_reason" for c in CRIT}


def flatten(path):
    """sample_id -> {crit: choice, crit_reason: text, notes: text, _data: {...}}"""
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for it in d:
        data = it.get("data", {})
        sid = data.get("sample_id")
        anns = it.get("annotations") or []
        if not sid or not anns:
            continue
        rec = {"_data": data, "notes": ""}
        for r in anns[0].get("result", []):
            fn = r.get("from_name")
            v = r.get("value", {})
            if fn in CRIT:
                ch = v.get("choices", [])
                rec[fn] = ch[0] if ch else ""
            elif fn in REASON.values() or fn == "notes":
                txt = v.get("text", [])
                rec[fn] = (txt[0] if isinstance(txt, list) and txt else (txt or ""))
        out[sid] = rec
    return out


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return None, None
    po = sum(1 for a, b in pairs if a == b) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum((ca.get(k, 0) / n) * (cb.get(k, 0) / n) for k in set(ca) | set(cb))
    if abs(1 - pe) < 1e-12:
        return po, None
    return po, (po - pe) / (1 - pe)


def main():
    fj = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PHASE, "results", "llm_judge", "judge-labels.json")
    fs = sys.argv[2] if len(sys.argv) > 2 else os.path.join(PHASE, "data", "human_annotation", "subham-labels.json")
    fr = sys.argv[3] if len(sys.argv) > 3 else os.path.join(PHASE, "data", "human_annotation", "reevu-labels.json")
    ft = sys.argv[4] if len(sys.argv) > 4 else os.path.join(PHASE, "data", "task_setup", "tasks.json")
    out = sys.argv[5] if len(sys.argv) > 5 else os.path.join(PHASE, "results", "llm_judge", "comparison_three.html")

    J, S, R = flatten(fj), flatten(fs), flatten(fr)
    tasks = {t["data"]["sample_id"]: t["data"] for t in json.load(open(ft, encoding="utf-8"))}
    order = [t["data"]["sample_id"] for t in json.load(open(ft, encoding="utf-8"))]
    common = [s for s in order if s in J and s in S and s in R]
    esc = html.escape

    # --- pairwise agreement summary (S-R, J-S, J-R) ---
    def pstat(A, B):
        row = {}
        for c in CRIT:
            pairs = [(A[s].get(c, ""), B[s].get(c, "")) for s in common
                     if A[s].get(c, "") != "" and B[s].get(c, "") != ""]
            po, k = kappa(pairs)
            row[c] = (f"{po*100:.0f}%" if po is not None else "—",
                      f"{k:.2f}" if isinstance(k, float) else "—")
        return row
    pairs_named = [("subham vs reevu", pstat(S, R)),
                   ("judge vs subham", pstat(J, S)),
                   ("judge vs reevu", pstat(J, R))]
    head = "".join(f"<th>{c}</th>" for c in CRIT)
    stat_rows = ""
    for name, row in pairs_named:
        cells = "".join(f"<td>{row[c][0]}<br><b>κ {row[c][1]}</b></td>" for c in CRIT)
        stat_rows += f"<tr><td class='c'>{name}</td>{cells}</tr>"

    # --- per-sample cards ---
    cards = []
    total_dis = 0
    for sid in common:
        j, s, r = J[sid], S[sid], R[sid]
        data = tasks.get(sid, j["_data"])
        crit_rows = []
        card_dis = 0
        for c in CRIT:
            vj, vs, vr = j.get(c, ""), s.get(c, ""), r.get(c, "")
            vals = [x for x in (vs, vr, vj) if x]
            agree = len(set(vals)) <= 1
            if not agree:
                card_dis += 1

            def cell(v, allvals):
                cls = "" if (v and allvals.count(v) == len(allvals)) else "diff"
                return f"<td class='{cls}'>{esc(v) or '—'}</td>"
            reason = esc(j.get(REASON[c], "") or "")
            rcell = f"<td class='rz'>{reason}</td>"
            crit_rows.append(
                f"<tr class='{'dis' if not agree else ''}'><td class='c'>{c}</td>"
                f"{cell(vs,[vs,vr,vj])}{cell(vr,[vs,vr,vj])}{cell(vj,[vs,vr,vj])}{rcell}</tr>")
        total_dis += card_dis
        note = esc(j.get("notes", "") or "—")
        dlg = ("<details><summary>dialogue</summary><div class='dlg'>"
               f"<b>STORY</b><br>{esc(data.get('story',''))}<br><br>"
               f"<b>PRIORS</b><br>{esc(data.get('priors',''))}<br><br>"
               f"<b>QUERY</b><br>{esc(data.get('query',''))}<br><br>"
               f"<b>CLARIFICATION</b><br>{esc(data.get('clarification',''))}<br><br>"
               f"<b>BRANCHES</b><br>{esc(data.get('branches','')).replace(chr(10),'<br>')}</div></details>")
        cards.append(
            f"""<div class='card' data-dis='{card_dis}'><div class='hd'>
              <span class='rel'>{esc(data.get('relation',''))}</span>
              <span class='sid'>{esc(sid)}</span>
              <span class='badge'>{card_dis} diff</span></div>
              <div class='q'>{esc(data.get('query',''))}</div>
              <table><thead><tr><th>criterion</th><th>subham</th><th>reevu</th>
                <th>judge</th><th>judge rationale</th></tr></thead>
              <tbody>{''.join(crit_rows)}</tbody></table>
              <div class='notes'><b>judge notes:</b> {note}</div>{dlg}</div>""")

    doc = f"""<!doctype html><meta charset=utf-8><title>3-way annotation comparison</title><style>
body{{font-family:-apple-system,Segoe UI,Roboto,Arial;margin:24px;background:#f6f7f9;color:#1a1a1a}}
h1{{font-size:20px}} h2{{font-size:15px;margin:16px 0 8px}}
.sum{{background:#fff;border:1px solid #e3e6ec;border-radius:8px;padding:12px 16px;margin-bottom:16px}}
.stat{{border-collapse:collapse;font-size:13px}} .stat th,.stat td{{border:1px solid #e3e6ec;padding:5px 12px;text-align:center}}
.stat th{{background:#eef2f8}} .stat td.c{{text-align:left;font-weight:700;color:#333}}
.legend{{font-size:13px;color:#444;background:#fbfbf4;border-left:3px solid #d9a23b;padding:8px 12px;margin:8px 0}}
.card{{background:#fff;border:1px solid #e3e6ec;border-radius:10px;padding:12px 16px;margin:14px 0}}
.hd{{display:flex;gap:12px;align-items:center;margin-bottom:4px}}
.rel{{font-weight:700;color:#2E5AAC}} .sid{{font-family:Consolas,monospace;font-size:11px;color:#888}}
.badge{{margin-left:auto;font-size:12px;font-weight:700;padding:2px 8px;border-radius:10px;background:#eef0f3;color:#555}}
.card[data-dis='0'] .badge{{background:#e7f3ea;color:#2e7d4f}}
.q{{font-weight:600;margin:6px 0 10px}}
.card table{{border-collapse:collapse;font-size:14px;width:100%}} .card th,.card td{{border:1px solid #e3e6ec;padding:4px 10px;text-align:left}}
.card th{{background:#eef2f8}} td.c{{font-family:Consolas,monospace;color:#555;font-weight:700}}
td.rz{{font-size:12px;color:#444;max-width:520px}}
tr.dis td.c{{background:#fbdcdc}} td.diff{{background:#fde8e8;font-weight:700}}
.notes{{margin:8px 0;font-size:13px;background:#fbfbf4;border-left:3px solid #6a9bd8;padding:6px 10px}}
details{{margin-top:8px}} summary{{cursor:pointer;color:#2E5AAC;font-size:13px}}
.dlg{{white-space:pre-wrap;font-size:13px;background:#fafbfd;border:1px solid #eee;border-radius:6px;padding:8px;margin-top:6px}}
</style>
<h1>Three-way comparison &mdash; subham vs reevu vs LLM judge (Claude Opus 4.8)</h1>
<div class='sum'>Common samples: <b>{len(common)}</b> &nbsp;|&nbsp; criteria: {', '.join(CRIT)}
 &nbsp;|&nbsp; total three-way disagreements: <b>{total_dis}</b>
<h2>Pairwise agreement (raw % + Cohen's κ)</h2>
<table class='stat'><thead><tr><th>pair</th>{head}</tr></thead><tbody>{stat_rows}</tbody></table>
<div class='legend'>A cell is shaded red when that annotator differs from the other two on that criterion.
The <b>judge rationale</b> column and <b>judge notes</b> are the LLM judge's own reasoning
(blind draft &rarr; critique &rarr; debiased final per judge_protocol.md). Human&ndash;human κ is the
ceiling: read judge alignment relative to the subham-vs-reevu row, not to 1.0.</div>
<label><input type=checkbox onclick="document.body.classList.toggle('hideagree',this.checked)">
 show only samples with disagreements</label></div>
<style>body.hideagree .card[data-dis='0']{{display:none}}</style>
{''.join(cards)}"""
    open(out, "w", encoding="utf-8").write(doc)
    print(f"common samples: {len(common)} | total 3-way disagreements: {total_dis}")
    print(f"wrote {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
