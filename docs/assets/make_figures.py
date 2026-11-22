#!/usr/bin/env python3
"""Regenerate the README's result charts as SVG. Standard library only.

Every number is read from files already in the repo, never typed in by hand:

  phase2_detection.svg  <- evaluation/phase2/docs/experiment_ledger.md  (Exp 19 and Exp 20 tables)
  phase1_agreement.svg  <- evaluation/phase1/results/*/agreement_*.csv
  phase1_quality.svg    <- evaluation/phase1/data/human_annotation/{reevu,subham}-labels.json

Run from anywhere:   python docs/assets/make_figures.py

Colors are the reference data-viz palette's first three categorical slots, which are
validated colorblind-safe as a set in both light and dark mode. Each SVG carries its own
light and dark colors (prefers-color-scheme), so it reads on GitHub's light and dark themes.
"""

import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LEDGER = REPO / "evaluation" / "phase2" / "docs" / "experiment_ledger.md"
P1 = REPO / "evaluation" / "phase1"

FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

# Light / dark tokens. s1 = slot 1 blue, s2 = slot 2 orange, s3 = slot 3 aqua.
STYLE = """<style>
.bg{fill:#fcfcfb}.ink{fill:#0b0b0b}.ink2{fill:#52514e}.muted{fill:#7a7975}
.grid{stroke:#e6e5e1}.axis{stroke:#b9b8b2}.ref{stroke:#7a7975}
.s1{fill:#2a78d6}.s2{fill:#eb6834}.s3{fill:#1baf7a}
.s1l{stroke:#2a78d6}.s2l{stroke:#eb6834}.s3l{stroke:#1baf7a}
.ring{stroke:#fcfcfb}
@media (prefers-color-scheme: dark){
.bg{fill:#1a1a19}.ink{fill:#f0efec}.ink2{fill:#c3c2b7}.muted{fill:#9a998f}
.grid{stroke:#2f2f2c}.axis{stroke:#4a4a45}.ref{stroke:#9a998f}
.s1{fill:#3987e5}.s2{fill:#d95926}.s3{fill:#199e70}
.s1l{stroke:#3987e5}.s2l{stroke:#d95926}.s3l{stroke:#199e70}
.ring{stroke:#1a1a19}}
</style>"""


def esc(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg(width, height, body, title, desc):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d" '
        f'font-family="{FONT}">\n<title id="t">{esc(title)}</title>\n<desc id="d">{esc(desc)}</desc>\n'
        f"{STYLE}\n"
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}" rx="12"/>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def text(x, y, s, cls="ink2", size=12, anchor="start", weight=400, extra=""):
    return (
        f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
        f'text-anchor="{anchor}" font-weight="{weight}" {extra}>{esc(s)}</text>'
    )


def vbar(x, w, base, end, cls, r=4):
    """Vertical bar from baseline `base` to `end` (px); rounded only at the data end."""
    h = abs(base - end)
    r = min(r, h, w / 2)
    if end <= base:  # grows up
        return (f'<path class="{cls}" d="M{x:.1f},{base:.1f} V{end + r:.1f} Q{x:.1f},{end:.1f} {x + r:.1f},{end:.1f} '
                f'H{x + w - r:.1f} Q{x + w:.1f},{end:.1f} {x + w:.1f},{end + r:.1f} V{base:.1f} Z"/>')
    return (f'<path class="{cls}" d="M{x:.1f},{base:.1f} V{end - r:.1f} Q{x:.1f},{end:.1f} {x + r:.1f},{end:.1f} '
            f'H{x + w - r:.1f} Q{x + w:.1f},{end:.1f} {x + w:.1f},{end - r:.1f} V{base:.1f} Z"/>')


def hbar(base, end, y, h, cls, r=4):
    """Horizontal bar from x=`base` to x=`end`; rounded only at the data end."""
    r = min(r, max(end - base, 0), h / 2)
    return (f'<path class="{cls}" d="M{base:.1f},{y:.1f} H{end - r:.1f} Q{end:.1f},{y:.1f} {end:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{end:.1f},{y + h:.1f} {end - r:.1f},{y + h:.1f} H{base:.1f} Z"/>')


def legend(x, y, items):
    """items: [(label, class)] laid out in one row; returns (svg parts, width)."""
    out, cx = [], x
    for label, cls in items:
        out.append(f'<rect class="{cls}" x="{cx:.1f}" y="{y - 9:.1f}" width="12" height="12" rx="3"/>')
        out.append(text(cx + 18, y + 1, label, "ink2", 12))
        cx += 18 + len(label) * 6.6 + 22
    return out, cx - x


# ── Phase 2: detection quality vs training stories ───────────────────────────

def ledger_section(exp):
    lines = LEDGER.read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(f"## Experiment {exp} "))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return lines[start:end]


def first_number(cells):
    for c in cells:
        c = c.strip().strip("*")
        if re.fullmatch(r"\d+\.\d+", c):
            return float(c)
    raise ValueError(f"no number in {cells}")


def parse_exp(exp):
    """Return {'real': [(stories, mean, std)], 'syn': [...], 'floor': x, 'probe': x|None}."""
    out = {"real": [], "syn": [], "floor": None, "probe": None}
    for line in ledger_section(exp):
        if not line.startswith("| **"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        name = cells[0].strip("*")
        m = re.fullmatch(r"(real|syn)(\d+)", name)
        if m:
            stories = int(cells[1])
            # PR-AUC is the first "mean±std" cell in the row.
            for c in cells[2:]:
                pm = re.search(r"([\d.]+)±([\d.]+)", c.replace("*", ""))
                if pm:
                    out[m.group(1)].append((stories, float(pm.group(1)), float(pm.group(2))))
                    break
        elif name.startswith("majority"):
            out["floor"] = first_number(cells[1:])
        elif name == "real position probe":
            out["probe"] = first_number(cells[1:])
    assert len(out["real"]) == 7 and len(out["syn"]) == 7, f"Exp {exp}: expected 7 scales"
    return out


def phase2_chart():
    panels = [(parse_exp(19), "Question only", "Exp 19"), (parse_exp(20), "Full dialogue", "Exp 20")]
    W, H = 860, 420
    top, bottom = 124, 350
    y_lo, y_hi = 0.03, 0.09
    x_lo, x_hi = 60, 330
    pw, gap, left = 300, 116, 74
    floor_dash, probe_dash = "6 4", "2 3"

    def ypx(v):
        return bottom - (v - y_lo) / (y_hi - y_lo) * (bottom - top)

    body = [
        text(24, 34, "Ambiguity detection on the real Abg-CoQA test set", "ink", 17, weight=600),
        text(24, 56, "ModernBERT trained on our synthetic dialogues vs on real Abg-CoQA dialogues from the same stories. "
                     "Mean ± 1 std over 5 seeds.", "ink2", 12),
    ]
    leg, lw = legend(24, 82, [("Synthetic (ours)", "s1"), ("Real Abg-CoQA", "s2")])
    body += leg
    # Reference-line entries, drawn with the same dash patterns as in the plot.
    rx = 24 + lw
    for dash, lab in [(floor_dash, "constant guess (= share of ambiguous turns)"),
                      (probe_dash, "turn-count-only baseline")]:
        body.append(f'<line class="ref" x1="{rx:.1f}" x2="{rx + 24:.1f}" y1="78" y2="78" stroke-width="1.5" '
                    f'stroke-dasharray="{dash}"/>')
        body.append(text(rx + 30, 83, lab, "ink2", 12))
        rx += 30 + len(lab) * 6.3 + 22
    for k, (p, name, exp) in enumerate(panels):
        x0 = left + k * (pw + gap)

        def xpx(s, x0=x0):
            return x0 + (s - x_lo) / (x_hi - x_lo) * pw

        body.append(text(x0, top - 14, f"{name}  ·  {exp}", "ink", 13, weight=600))
        for t in [0.03, 0.05, 0.07, 0.09]:
            body.append(f'<line class="grid" x1="{x0:.1f}" x2="{x0 + pw:.1f}" y1="{ypx(t):.1f}" y2="{ypx(t):.1f}" stroke-width="1"/>')
            body.append(text(x0 - 8, ypx(t) + 4, f"{t:.2f}", "muted", 11, "end"))
        for s in [100, 200, 300]:
            body.append(text(xpx(s), bottom + 18, str(s), "muted", 11, "middle"))
        body.append(text(x0 + pw / 2, bottom + 38, "training stories", "ink2", 12, "middle"))
        if k == 0:
            body.append(text(18, (top + bottom) / 2, "PR-AUC", "ink2", 12, "middle",
                             extra=f'transform="rotate(-90 18 {(top + bottom) / 2:.1f})"'))
        # reference lines
        refs = [(p["floor"], floor_dash)]
        if p["probe"] is not None:
            refs.append((p["probe"], probe_dash))
        for v, dash in refs:
            body.append(f'<line class="ref" x1="{x0:.1f}" x2="{x0 + pw:.1f}" y1="{ypx(v):.1f}" y2="{ypx(v):.1f}" '
                        f'stroke-width="1.5" stroke-dasharray="{dash}"/>')
        for src, fcls, lcls in [("real", "s2", "s2l"), ("syn", "s1", "s1l")]:
            pts = p[src]
            band = [f"{xpx(s):.1f},{ypx(m + d):.1f}" for s, m, d in pts] + \
                   [f"{xpx(s):.1f},{ypx(m - d):.1f}" for s, m, d in reversed(pts)]
            body.append(f'<polygon class="{fcls}" fill-opacity="0.14" points="{" ".join(band)}"/>')
            line = " ".join(f"{xpx(s):.1f},{ypx(m):.1f}" for s, m, _ in pts)
            body.append(f'<polyline class="{lcls}" fill="none" stroke-width="2" stroke-linejoin="round" points="{line}"/>')
            for s, m, _ in pts:
                body.append(f'<circle class="{fcls} ring" cx="{xpx(s):.1f}" cy="{ypx(m):.1f}" r="4" stroke-width="2"/>')
            # direct label at the right end
            s, m, _ = pts[-1]
            body.append(text(xpx(s) + 8, ypx(m) + 4, "Synthetic" if src == "syn" else "Real", "ink2", 11))
    desc = ("Two panels of PR-AUC versus number of training stories (82 to 312). Question-only input: synthetic "
            "is above real at every size, peaking at 0.082 against a 0.048 constant-guess floor. Full-dialogue input: "
            "real is above synthetic at most sizes, and both sit near a 0.058 turn-count probe.")
    return svg(W, H, body, "Ambiguity detection: synthetic vs real training data", desc)


# ── Phase 1: agreement (Cohen's kappa) ───────────────────────────────────────

def read_kappa(path):
    with open(path, encoding="utf-8") as f:
        return {r["criterion"]: float(r["cohens_kappa"]) for r in csv.DictReader(f) if r["cohens_kappa"]}


def phase1_agreement_chart():
    crit = [("a1", "A1 query type"), ("a2", "A2 priors resolve"), ("b1", "B1 right action"),
            ("c1a", "C1a clarification aim"), ("c3", "C3 no answer leak")]
    series = [
        ("Human vs human", "s2", read_kappa(P1 / "results/human_annotation/agreement_reevu_vs_subham.csv")),
        ("Judge vs annotator S", "s1", read_kappa(P1 / "results/llm_judge/agreement_judge_vs_subham.csv")),
        ("Judge vs annotator R", "s3", read_kappa(P1 / "results/llm_judge/agreement_judge_vs_reevu.csv")),
    ]
    W, H = 860, 360
    left, right, top, bottom = 70, 840, 96, 300
    v_lo, v_hi = -0.2, 1.0

    def ypx(v):
        return bottom - (v - v_lo) / (v_hi - v_lo) * (bottom - top)

    body = [
        text(24, 34, "How well the LLM judge agrees with human annotators", "ink", 17, weight=600),
        text(24, 56, "Cohen's κ on 50 generated dialogues. The human-vs-human bar is the ceiling a judge can be expected to reach.",
             "ink2", 12),
    ]
    leg, _ = legend(24, 80, [(n, c) for n, c, _ in series])
    body += leg
    for t in [-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        cls = "axis" if t == 0 else "grid"
        body.append(f'<line class="{cls}" x1="{left}" x2="{right}" y1="{ypx(t):.1f}" y2="{ypx(t):.1f}" stroke-width="1"/>')
        body.append(text(left - 8, ypx(t) + 4, f"{t:.1f}", "muted", 11, "end"))
    body.append(text(18, (top + bottom) / 2, "Cohen's κ", "ink2", 12, "middle",
                     extra=f'transform="rotate(-90 18 {(top + bottom) / 2:.1f})"'))
    group_w = (right - left) / len(crit)
    bw, gap = 30, 2
    for i, (key, label) in enumerate(crit):
        gx = left + i * group_w + (group_w - (3 * bw + 2 * gap)) / 2
        for j, (_, cls, vals) in enumerate(series):
            v = vals.get(key, 0.0)
            body.append(vbar(gx + j * (bw + gap), bw, ypx(0), ypx(v), cls))
        body.append(text(left + i * group_w + group_w / 2, bottom + 20, label, "ink2", 12, "middle"))
    desc = ("Grouped bars of Cohen's kappa for five rubric criteria. Answer leakage (C3) has the highest agreement: "
            "0.55 between humans and 0.85 between the judge and one annotator. Query type (A1) is 0.33 between humans. "
            "A2 is near zero for everyone because almost every label is the same value.")
    return svg(W, H, body, "LLM judge vs human agreement", desc)


# ── Phase 1: how the humans rated the dialogues ─────────────────────────────

def label_counts(path):
    counts = {}
    for item in json.load(open(path, encoding="utf-8")):
        anns = item.get("annotations") or []
        if not anns:
            continue
        for r in anns[0].get("result", []):
            ch = r.get("value", {}).get("choices", [])
            if ch:
                counts.setdefault(r.get("from_name"), {}).setdefault(ch[0], 0)
                counts[r["from_name"]][ch[0]] += 1
    return counts


def phase1_quality_chart():
    rows = [("e1a", "yes", "Final answers faithful to story"),
            ("e1b", "none", "No hallucination anywhere"),
            ("d1", "all-match", "Final answer matches the choice"),
            ("c2", "yes", "Clarification options distinct"),
            ("d2", "yes", "Branch answers genuinely differ"),
            ("d3", "adequate", "Each final answer complete"),
            ("b1", "correct", "Clarifying was the right action"),
            ("c3", "yes", "Clarification leaks no answer")]
    ann = [("Annotator R", "s2", label_counts(P1 / "data/human_annotation/reevu-labels.json")),
           ("Annotator S", "s1", label_counts(P1 / "data/human_annotation/subham-labels.json"))]
    W, H = 860, 96 + len(rows) * 40 + 50
    lx, x0, x1, top = 24, 270, 820, 100

    def xpx(pct):
        return x0 + pct / 100 * (x1 - x0)

    body = [
        text(24, 34, "How two human annotators rated 50 generated dialogues", "ink", 17, weight=600),
        text(24, 56, "Share of dialogues that passed each rubric criterion (rubric v2).", "ink2", 12),
    ]
    leg, _ = legend(24, 80, [(n, c) for n, c, _ in ann])
    body += leg
    bottom = top + len(rows) * 40
    for t in [0, 25, 50, 75, 100]:
        cls = "axis" if t == 0 else "grid"
        body.append(f'<line class="{cls}" x1="{xpx(t):.1f}" x2="{xpx(t):.1f}" y1="{top - 6}" y2="{bottom}" stroke-width="1"/>')
        body.append(text(xpx(t), bottom + 18, f"{t}%", "muted", 11, "middle"))
    bh, gap = 13, 2
    for i, (key, good, label) in enumerate(rows):
        y = top + i * 40
        body.append(text(lx, y + bh + 5, label, "ink2", 12))
        for j, (_, cls, counts) in enumerate(ann):
            n = sum(counts.get(key, {}).values()) or 1
            pct = 100 * counts.get(key, {}).get(good, 0) / n
            body.append(hbar(xpx(0), xpx(pct), y + j * (bh + gap), bh, cls))
    desc = ("Horizontal grouped bars, one pair per criterion. Faithfulness and no-hallucination are at 98-100% for both "
            "annotators. The weakest criterion is 'clarification leaks no answer' at 66% and 72%; 'clarifying was the "
            "right action' is 78% for both.")
    return svg(W, H, body, "Human ratings of generated dialogues", desc)


# ── Method figure: graph trajectories -> multi-turn / multi-hop dialogue ──────
#
# The graph is the real multi-hop test graph (story "multihop_authorship_story3",
# Research.md §1); the dialogue follows the pipeline's tree for it, with turns
# shortened and clarifications written in the current names-only style.

TRAJ_STYLE = """<style>
.bg{fill:#fcfcfb}.ink{fill:#0b0b0b}.ink2{fill:#52514e}.muted{fill:#7a7975}
.person{fill:#fcfcfb;stroke:#0b0b0b}.way{fill:#fcfcfb;stroke:#7a7975}.qn{fill:#0b0b0b}.qt{fill:#fcfcfb}
.card{fill:#fcfcfb}.lab{fill:#fcfcfb}.con{stroke:#b9b8b2}.sep{stroke:#e6e5e1}.num{fill:#0b0b0b}
.t1{stroke:#2a78d6}.t2{stroke:#eb6834}.t3{stroke:#1baf7a}.t4{stroke:#eda100}
.f1{fill:#2a78d6}.f2{fill:#eb6834}.f3{fill:#1baf7a}.f4{fill:#eda100}
.fork{fill:#fcfcfb;stroke:#0b0b0b}
@media (prefers-color-scheme: dark){
.bg{fill:#1a1a19}.ink{fill:#f0efec}.ink2{fill:#c3c2b7}.muted{fill:#9a998f}
.person{fill:#1a1a19;stroke:#f0efec}.way{fill:#1a1a19;stroke:#9a998f}.qn{fill:#f0efec}.qt{fill:#1a1a19}
.card{fill:#1a1a19}.lab{fill:#1a1a19}.con{stroke:#55554f}.sep{stroke:#2f2f2c}.num{fill:#0b0b0b}
.t1{stroke:#3987e5}.t2{stroke:#d95926}.t3{stroke:#199e70}.t4{stroke:#c98500}
.f1{fill:#3987e5}.f2{fill:#d95926}.f3{fill:#199e70}.f4{fill:#c98500}
.fork{fill:#1a1a19;stroke:#f0efec}}
</style>"""


def trajectory_figure():
    """The real multi-hop test graph drawn as a network, its four question-to-answer paths as
    parallel coloured lines (metro-map style), and the dialogue tree those paths become."""
    import math

    W, H = 980, 560
    b = [TRAJ_STYLE, f'<rect class="bg" width="{W}" height="{H}" rx="12"/>']

    # ── graph layout (real graph: story "multihop_authorship_story3") ──
    N = {  # key: (x, y, kind, label)
        "Q": (60, 290, "q", "Q"),
        "Marsh": (178, 172, "person", "Marsh"),
        "Reyes": (178, 408, "person", "Reyes"),
        "TF": (300, 252, "way", "task force"),
        "Doyle": (420, 312, "person", "Doyle"),
        "Hale": (322, 432, "person", "Hale"),
        "CR": (372, 102, "card", "Crime Report"),
        "FN": (515, 232, "card", "Field Notes"),
        "AM": (508, 432, "card", "Arrest Memo"),
        "WS": (338, 486, "card", "Witness Statement"),
    }
    # (from, to, relation, paths on this edge). Q→subject edges are the question's readings.
    E = [("Q", "Marsh", None, [1, 2, 3]), ("Q", "Reyes", None, [4]),
         ("Marsh", "CR", "WROTE", [1]), ("Marsh", "TF", "LEADS", [2, 3]),
         ("TF", "Doyle", "INCLUDES", [2, 3]), ("Doyle", "FN", "WROTE", [2]),
         ("Doyle", "Hale", "SUPERVISES", [3]), ("Hale", "AM", "WROTE", [3]),
         ("Reyes", "WS", "WROTE", [4])]
    GAP = 6.0  # spacing between parallel path lines

    def perp(p, q):
        dx, dy = q[0] - p[0], q[1] - p[1]
        length = math.hypot(dx, dy)
        return -dy / length, dx / length

    # Lines first, so nodes sit on top and hide the joints (metro-map style).
    for a, c, _, paths in E:
        (x1, y1), (x2, y2) = N[a][:2], N[c][:2]
        px, py = perp((x1, y1), (x2, y2))
        for i, t in enumerate(paths):
            off = (i - (len(paths) - 1) / 2) * GAP
            dash = ' stroke-dasharray="1 7"' if a == "Q" else ""
            width = 3 if a == "Q" else 4
            b.append(f'<line class="t{t}" x1="{x1 + px * off:.1f}" y1="{y1 + py * off:.1f}" '
                     f'x2="{x2 + px * off:.1f}" y2="{y2 + py * off:.1f}" stroke-width="{width}" '
                     f'stroke-linecap="round"{dash}/>')
    # Relation labels beside each edge's midpoint, on a surface-coloured chip.
    label_side = {("Marsh", "CR"): -1, ("Marsh", "TF"): 1, ("TF", "Doyle"): -1, ("Doyle", "FN"): -1,
                  ("Doyle", "Hale"): 1, ("Hale", "AM"): -1, ("Reyes", "WS"): -1}
    for a, c, rel, paths in E:
        if not rel:
            continue
        (x1, y1), (x2, y2) = N[a][:2], N[c][:2]
        px, py = perp((x1, y1), (x2, y2))
        s = label_side[(a, c)]
        d = 13 + (len(paths) - 1) * GAP / 2
        mx, my = (x1 + x2) / 2 + px * d * s, (y1 + y2) / 2 + py * d * s
        w = len(rel) * 6.4 + 10
        b.append(f'<rect class="lab" x="{mx - w / 2:.1f}" y="{my - 8:.1f}" width="{w:.1f}" height="16" rx="8"/>')
        b.append(text(mx, my + 3.5, rel, "muted", 9.5, "middle", 700, 'letter-spacing="0.4"'))

    def fork(cx, cy):
        b.append(f'<rect class="fork" x="{cx - 8:.1f}" y="{cy - 8:.1f}" width="16" height="16" rx="3" '
                 f'transform="rotate(45 {cx:.1f} {cy:.1f})" stroke-width="2"/>')
        b.append(text(cx, cy + 4, "?", "ink", 11, "middle", 700))

    def badge(cx, cy, n):
        b.append(f'<circle class="f{n}" cx="{cx:.1f}" cy="{cy:.1f}" r="10"/>')
        b.append(text(cx, cy + 4, str(n), "num", 11, "middle", 700))

    card_path = {"CR": 1, "FN": 2, "AM": 3, "WS": 4}
    for key, (x, y, kind, label) in N.items():
        if kind == "q":
            b.append(f'<circle class="qn" cx="{x}" cy="{y}" r="21"/>')
            b.append(text(x, y + 5, "Q", "qt", 14, "middle", 700))
        elif kind == "person":
            b.append(f'<circle class="person" cx="{x}" cy="{y}" r="29" stroke-width="2"/>')
            b.append(text(x, y + 4.5, label, "ink", 12.5, "middle", 700))
        elif kind == "way":
            b.append(f'<circle class="way" cx="{x}" cy="{y}" r="26" stroke-width="1.5" stroke-dasharray="3 3"/>')
            b.append(text(x, y - 2, "task", "ink2", 11, "middle"))
            b.append(text(x, y + 11, "force", "ink2", 11, "middle"))
        else:
            n = card_path[key]
            w, h = len(label) * 6.9 + 44, 36
            b.append(f'<rect class="card t{n}" x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w:.1f}" height="{h}" '
                     f'rx="8" stroke-width="2"/>')
            badge(x - w / 2, y, n)
            b.append(text(x + 6, y + 4.5, label, "ink", 12, "middle", 600))
    fork(N["Q"][0] + 34, N["Q"][1])
    fork(N["Doyle"][0] + 44, N["Doyle"][1] + 16)

    b.append(text(24, 34, "1 · THE KNOWLEDGE GRAPH", "muted", 11, weight=600, extra='letter-spacing="1"'))
    b.append(text(24, 54, "Who WROTE something? Four people, four paths from the question to an answer.", "ink2", 12))
    # legend, two rows under the graph
    ly = 524
    b.append(f'<circle class="qn" cx="32" cy="{ly - 4}" r="8"/>')
    b.append(text(46, ly, "the user's question", "ink2", 11))
    b.append(f'<circle class="person" cx="182" cy="{ly - 4}" r="8" stroke-width="1.5"/>')
    b.append(text(196, ly, "entity", "ink2", 11))
    b.append(f'<circle class="way" cx="262" cy="{ly - 4}" r="8" stroke-width="1.5" stroke-dasharray="2 2"/>')
    b.append(text(276, ly, "waypoint", "ink2", 11))
    b.append(f'<rect class="card t1" x="346" y="{ly - 12}" width="22" height="16" rx="4" stroke-width="2"/>')
    b.append(text(376, ly, "answer", "ink2", 11))
    fork(452, ly - 4)
    b.append(text(466, ly, "the assistant asks", "ink2", 11))
    ly2 = ly + 22
    for i, t in enumerate([1, 2, 3, 4]):
        b.append(f'<line class="t{t}" x1="{24 + i * 7}" y1="{ly2 - 14}" x2="{24 + i * 7}" y2="{ly2 + 2}" '
                 f'stroke-width="4" stroke-linecap="round"/>')
    b.append(text(58, ly2, "one line per path; lines run side by side where paths share edges", "ink2", 11))

    # ── right: the dialogue tree ──
    x0 = 620
    b.append(f'<line class="sep" x1="{x0 - 22}" x2="{x0 - 22}" y1="28" y2="{H - 28}" stroke-width="1"/>')
    b.append(text(x0, 34, "2 · THE DIALOGUE IT BECOMES", "muted", 11, weight=600, extra='letter-spacing="1"'))
    b.append(text(x0, 54, "One clarification per fork, one dialogue per path", "ink2", 12))

    y = 100
    b.append(text(x0, y, "USER", "muted", 10.5, weight=600))
    b.append(text(x0 + 74, y, "Who wrote what in this corruption case?", "ink", 12.5, weight=600))
    fork(x0 + 6, y + 32)
    b.append(text(x0 + 22, y + 36, "ASSISTANT", "muted", 10.5, weight=600))
    b.append(text(x0 + 94, y + 36, "Marsh, Doyle's side, or Reyes?", "ink", 12.5))
    tx = x0 + 26
    rows = [(1, "Marsh.", "Marsh wrote the Crime Report.", 0),
            (None, "Doyle's side of the task force.", None, 0),
            (2, "Doyle.", "Doyle wrote the Field Notes.", 1),
            (3, "Hale.", "Hale wrote the Arrest Memo.", 1),
            (4, "Reyes.", "Reyes wrote the Witness Statement.", 0)]
    y += 78
    trunk_top, trunk_bot, sub_top, sub_bot = y - 24, y, None, None
    for n, reply, answer, depth in rows:
        bx = tx + 16 + depth * 34
        if depth == 0:
            trunk_bot = y
        else:
            sub_bot = y
        b.append(f'<line class="con" x1="{bx - 16:.1f}" x2="{bx - 4:.1f}" y1="{y - 4:.1f}" y2="{y - 4:.1f}" stroke-width="1.5"/>')
        if n is None:
            b.append(text(bx + 2, y, f'"{reply}"', "ink", 12.5, weight=600))
            fork(bx + 10, y + 28)
            b.append(text(bx + 26, y + 32, "Doyle himself, or Hale?", "ink", 12.5))
            b.append(text(bx + 176, y + 32, "← asks again", "ink2", 11, weight=600))
            sub_top = y + 46
            y += 66
            continue
        badge(bx + 8, y - 4, n)
        b.append(text(bx + 24, y, f'"{reply}"', "ink", 12.5, weight=600))
        b.append(text(bx + 24, y + 19, f"→ {answer}", "ink2", 12))
        y += 52
    b.append(f'<line class="con" x1="{tx:.1f}" x2="{tx:.1f}" y1="{trunk_top:.1f}" y2="{trunk_bot - 4:.1f}" stroke-width="1.5"/>')
    b.append(f'<line class="con" x1="{tx + 34:.1f}" x2="{tx + 34:.1f}" y1="{sub_top:.1f}" y2="{sub_bot - 4:.1f}" stroke-width="1.5"/>')

    b.append(text(x0, H - 96, "Paths 2 and 3 share Marsh → task force → Doyle,", "ink2", 12))
    b.append(text(x0, H - 78, "so the assistant has to ask twice: that is", "ink2", 12))
    b.append(text(x0, H - 60, "multi-hop clarification.", "ink2", 12, weight=600))
    b.append(text(x0, H - 36, "Real graph of a test story built for multi-hop.", "muted", 11))
    b.append(text(x0, H - 20, "Turns shortened; names-only clarifications.", "muted", 11))

    desc = ("Left: a knowledge graph drawn as a network. Marsh wrote the Crime Report and leads the task force, "
            "which includes Doyle; Doyle wrote the Field Notes and supervises Hale, who wrote the Arrest Memo; Reyes "
            "wrote the Witness Statement. Four numbered, coloured lines run from the question to each answer, side by "
            "side where paths share edges; forks are marked at the question and at Doyle. Right: the dialogue these "
            "paths become. The user asks who wrote what; the assistant asks Marsh, Doyle's side, or Reyes; choosing "
            "Doyle's side leads to a second clarification, Doyle himself or Hale. Each numbered path ends in its own "
            "answer.")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
            f'aria-labelledby="t d" font-family="{FONT}">\n<title id="t">From graph paths to a multi-hop clarification '
            f'dialogue</title>\n<desc id="d">{esc(desc)}</desc>\n' + "\n".join(b) + "\n</svg>\n")


def main():
    for name, fn in [("kg_to_dialogue.svg", trajectory_figure),
                     ("phase2_detection.svg", phase2_chart),
                     ("phase1_agreement.svg", phase1_agreement_chart),
                     ("phase1_quality.svg", phase1_quality_chart)]:
        (HERE / name).write_text(fn(), encoding="utf-8")
        print("wrote", HERE / name)


if __name__ == "__main__":
    main()
