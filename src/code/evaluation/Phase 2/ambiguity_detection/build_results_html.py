"""Render a per-example results page: each real Abg-CoQA test turn, its dialogue,
the true label, the full-context ModernBERT prediction, and its probability.

Runs local CPU inference with the saved full-context checkpoint (fetched from Kaggle)
on data/test.jsonl, then writes a single self-contained results/predictions.html
(inline CSS/JS, theme-aware, filter + sort). Purely for inspection / error analysis.

Run:  python build_results_html.py
"""

import html
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "_done" / "model_full_context"
TEST = HERE / "data" / "test.jsonl"
OUT = HERE / "results" / "predictions.html"
MAX_LENGTH = 1024
THRESHOLD = 0.5


def parse_input(input_text):
    """Split the serialized input back into (story, [(role, text)...]); last turn = target."""
    lines = input_text.split("\n")
    story = lines[0][6:] if lines[0].startswith("[CTX]") else ""
    turns = []
    for ln in lines[1:]:
        if ln.startswith("[USR] "):
            turns.append(("user", ln[6:]))
        elif ln.startswith("[ASST] "):
            turns.append(("assistant", ln[7:]))
    return story, turns


def predict(rows):
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tok.truncation_side = "left"  # preserve the target turn (matches training)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    probs = []
    texts = [r["input_text"] for r in rows]
    for i in range(0, len(texts), 8):
        enc = tok(texts[i:i + 8], truncation=True, max_length=MAX_LENGTH,
                  padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(**enc).logits.float()
        p = torch.softmax(logits, dim=-1)[:, 1]
        probs.extend(p.tolist())
    return probs


def esc(s):
    return html.escape(str(s))


def bucket(true, pred):
    return {(1, 1): "TP", (0, 0): "TN", (0, 1): "FP", (1, 0): "FN"}[(true, pred)]


def card(r, prob):
    true = r["label"]
    pred = int(prob >= THRESHOLD)
    b = bucket(true, pred)
    correct = true == pred
    story, turns = parse_input(r["input_text"])
    history, target = turns[:-1], turns[-1][1] if turns else ""

    turn_html = []
    for role, text in history:
        turn_html.append(
            f'<div class="turn {role}"><span class="who">{"User" if role=="user" else "Asst"}</span>'
            f'<span class="txt">{esc(text)}</span></div>'
        )
    turn_html.append(
        f'<div class="turn target"><span class="who">Target ▸</span>'
        f'<span class="txt">{esc(target)}</span></div>'
    )

    pct = round(prob * 100)
    return f"""
<article class="card {b.lower()}" data-bucket="{b}" data-correct="{int(correct)}" data-prob="{prob:.4f}">
  <header>
    <span class="badge {b.lower()}">{b}</span>
    <span class="verdict">{"✓ correct" if correct else "✗ wrong"}</span>
    <span class="sid">{esc(r["story_id"][:10])}… · turn {esc(r.get("turn_index"))}</span>
  </header>
  <div class="dialogue">{''.join(turn_html)}</div>
  <div class="pred">
    <span>true: <b class="lab l{true}">{"ambiguous" if true else "not ambiguous"}</b></span>
    <span>pred: <b class="lab l{pred}">{"ambiguous" if pred else "not ambiguous"}</b></span>
    <span class="probwrap" title="P(ambiguous) = {prob:.3f}">
      <span class="probbar"><span style="width:{pct}%"></span></span>{prob:.2f}
    </span>
  </div>
  <details class="story"><summary>story context</summary><p>{esc(story)}</p></details>
</article>"""


def main():
    rows = [json.loads(l) for l in open(TEST, encoding="utf-8")]
    print(f"scoring {len(rows)} test examples with {MODEL_DIR.name} (CPU)…")
    probs = predict(rows)

    tp = fp = tn = fn = 0
    for r, p in zip(rows, probs):
        b = bucket(r["label"], int(p >= THRESHOLD))
        tp += b == "TP"; fp += b == "FP"; tn += b == "TN"; fn += b == "FN"
    n = len(rows)
    acc = (tp + tn) / n
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0

    agg = {}
    rj = HERE / "results" / "results.json"
    if rj.exists():
        agg = json.loads(rj.read_text(encoding="utf-8"))
    pr_auc = agg.get("modernbert_full_context", {}).get("test", {}).get("at_0.5", {}).get("pr_auc")

    cards = "".join(card(r, p) for r, p in
                    sorted(zip(rows, probs), key=lambda rp: -rp[1]))

    tiles = [
        ("examples", n), ("accuracy", f"{acc:.0%}"), ("precision", f"{prec:.2f}"),
        ("recall", f"{rec:.2f}"), ("F1 (pos)", f"{f1:.2f}"),
        ("PR-AUC", f"{pr_auc:.2f}" if pr_auc is not None else "—"),
    ]
    tile_html = "".join(f'<div class="tile"><span class="v">{v}</span><span class="k">{k}</span></div>'
                        for k, v in tiles)
    cm_html = f"""
    <div class="cm">
      <div class="cmcell tp"><b>{tp}</b><span>TP</span></div>
      <div class="cmcell fn"><b>{fn}</b><span>FN</span></div>
      <div class="cmcell fp"><b>{fp}</b><span>FP</span></div>
      <div class="cmcell tn"><b>{tn}</b><span>TN</span></div>
    </div>"""

    page = _PAGE.replace("{{TILES}}", tile_html).replace("{{CM}}", cm_html).replace("{{CARDS}}", cards)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    print(f"confusion @0.5 — TP={tp} FP={fp} FN={fn} TN={tn} | acc={acc:.2f} P={prec:.2f} R={rec:.2f} F1={f1:.2f}")
    print(f"wrote {OUT}")


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ambiguity Detection — real Abg-CoQA predictions</title>
<style>
:root{
  --bg:#f6f7f9; --card:#fff; --ink:#1a1d21; --muted:#6b7280; --line:#e5e7eb;
  --tp:#16a34a; --fp:#dc2626; --fn:#d97706; --tn:#64748b; --accent:#2563eb;
}
@media (prefers-color-scheme:dark){:root{
  --bg:#0e1116; --card:#171b22; --ink:#e6e8eb; --muted:#9aa4b2; --line:#262c36;
  --tp:#4ade80; --fp:#f87171; --fn:#fbbf24; --tn:#94a3b8; --accent:#60a5fa;}}
:root[data-theme=dark]{--bg:#0e1116;--card:#171b22;--ink:#e6e8eb;--muted:#9aa4b2;--line:#262c36;
  --tp:#4ade80;--fp:#f87171;--fn:#fbbf24;--tn:#94a3b8;--accent:#60a5fa;}
:root[data-theme=light]{--bg:#f6f7f9;--card:#fff;--ink:#1a1d21;--muted:#6b7280;--line:#e5e7eb;
  --tp:#16a34a;--fp:#dc2626;--fn:#d97706;--tn:#64748b;--accent:#2563eb;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:28px 18px 80px}
h1{font-size:22px;margin:0 0 4px}
.sub{color:var(--muted);margin:0 0 20px;font-size:14px}
.tiles{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:14px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;
  padding:10px 14px;min-width:92px}
.tile .v{display:block;font-size:20px;font-weight:700}
.tile .k{color:var(--muted);font-size:12px}
.cm{display:grid;grid-template-columns:1fr 1fr;gap:6px;max-width:260px;margin:0 0 20px}
.cmcell{background:var(--card);border:1px solid var(--line);border-radius:8px;
  padding:8px 10px;display:flex;align-items:baseline;gap:8px}
.cmcell b{font-size:18px}.cmcell span{color:var(--muted);font-size:12px}
.cmcell.tp b{color:var(--tp)}.cmcell.fp b{color:var(--fp)}
.cmcell.fn b{color:var(--fn)}.cmcell.tn b{color:var(--tn)}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:16px;position:sticky;top:0;
  background:var(--bg);padding:8px 0;z-index:2}
.controls button{background:var(--card);border:1px solid var(--line);color:var(--ink);
  border-radius:999px;padding:6px 13px;cursor:pointer;font-size:13px}
.controls button.on{background:var(--accent);color:#fff;border-color:var(--accent)}
.card{background:var(--card);border:1px solid var(--line);border-left-width:4px;
  border-radius:10px;padding:14px 16px;margin-bottom:12px}
.card.tp{border-left-color:var(--tp)}.card.fp{border-left-color:var(--fp)}
.card.fn{border-left-color:var(--fn)}.card.tn{border-left-color:var(--tn)}
.card header{display:flex;align-items:center;gap:10px;margin-bottom:10px;font-size:13px}
.badge{font-weight:700;font-size:11px;padding:2px 7px;border-radius:6px;color:#fff}
.badge.tp{background:var(--tp)}.badge.fp{background:var(--fp)}
.badge.fn{background:var(--fn)}.badge.tn{background:var(--tn)}
.verdict{font-weight:600}.card[data-correct='0'] .verdict{color:var(--fp)}
.card[data-correct='1'] .verdict{color:var(--tp)}
.sid{margin-left:auto;color:var(--muted);font-variant-numeric:tabular-nums}
.dialogue{display:flex;flex-direction:column;gap:5px;margin-bottom:10px}
.turn{display:flex;gap:8px;font-size:14px}
.turn .who{flex:0 0 46px;color:var(--muted);font-size:12px;padding-top:1px}
.turn.assistant .who{color:var(--accent)}
.turn.target{background:color-mix(in srgb,var(--accent) 12%,transparent);
  border-radius:7px;padding:6px 8px;font-weight:600}
.turn.target .who{color:var(--accent);font-weight:700}
.pred{display:flex;flex-wrap:wrap;gap:16px;align-items:center;font-size:13px;
  color:var(--muted);border-top:1px solid var(--line);padding-top:10px}
.lab{font-weight:700}.lab.l1{color:var(--fn)}.lab.l0{color:var(--tn)}
.probwrap{margin-left:auto;display:flex;align-items:center;gap:8px;
  font-variant-numeric:tabular-nums;color:var(--ink)}
.probbar{width:120px;height:8px;background:var(--line);border-radius:5px;overflow:hidden}
.probbar span{display:block;height:100%;background:var(--accent)}
.story{margin-top:10px;font-size:13px}
.story summary{cursor:pointer;color:var(--muted)}
.story p{color:var(--muted);margin:8px 0 0;max-height:180px;overflow:auto}
</style></head>
<body><div class="wrap">
<h1>Ambiguity Detection — per-turn predictions</h1>
<p class="sub">Full-context ModernBERT · real, human-annotated Abg-CoQA test (unseen stories) · threshold 0.5 · sorted by P(ambiguous) ↓</p>
<div class="tiles">{{TILES}}</div>
{{CM}}
<div class="controls">
  <button class="on" data-f="all">All</button>
  <button data-f="wrong">Wrong only</button>
  <button data-f="FP">False positives</button>
  <button data-f="FN">False negatives</button>
  <button data-f="TP">True positives</button>
  <button data-f="TN">True negatives</button>
</div>
<div id="cards">{{CARDS}}</div>
</div>
<script>
const btns=[...document.querySelectorAll('.controls button')];
const cards=[...document.querySelectorAll('.card')];
btns.forEach(b=>b.onclick=()=>{
  btns.forEach(x=>x.classList.remove('on'));b.classList.add('on');
  const f=b.dataset.f;
  cards.forEach(c=>{
    let show = f==='all' || (f==='wrong'&&c.dataset.correct==='0') || c.dataset.bucket===f;
    c.style.display = show ? '' : 'none';
  });
});
</script></body></html>"""


if __name__ == "__main__":
    main()
