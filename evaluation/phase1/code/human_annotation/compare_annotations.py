#!/usr/bin/env python3
"""Side-by-side viewer for two Label Studio exports, joined on sample_id.
Shows a per-criterion agreement summary (raw % + Cohen's kappa, NA as a category)
at the top, then one card per shared sample with disagreements highlighted.
Usage: python compare_annotations.py fileA.json fileB.json [out.html]"""
import json, sys, os, html
from collections import Counter

CRIT=['a1','a2','b1','c1a','c1b','c2','c3','c4','d1','d2','d3','e1a','e1b']
PHASE=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..'))

def flatten(path):
    d=json.load(open(path,encoding='utf-8')); out={}
    for it in d:
        data=it.get('data',{}); sid=data.get('sample_id')
        anns=it.get('annotations') or []
        if not sid or not anns: continue
        rec={'_data':data,'notes':''}
        for r in anns[0].get('result',[]):
            fn=r.get('from_name'); v=r.get('value',{})
            if fn in CRIT:
                ch=v.get('choices',[]); rec[fn]=ch[0] if ch else ''
            elif fn=='notes':
                txt=v.get('text',[]); rec['notes']=(txt[0] if isinstance(txt,list) and txt else (txt or ''))
        out[sid]=rec
    return out

def kappa(pairs):
    n=len(pairs)
    if n==0: return None,None
    po=sum(1 for a,b in pairs if a==b)/n
    ca=Counter(a for a,_ in pairs); cb=Counter(b for _,b in pairs)
    cats=set(ca)|set(cb)
    pe=sum((ca.get(k,0)/n)*(cb.get(k,0)/n) for k in cats)
    if abs(1-pe)<1e-12: return po,None
    return po,(po-pe)/(1-pe)

def main():
    fa=sys.argv[1] if len(sys.argv)>1 else os.path.join(PHASE,'data','human_annotation','reevu-labels.json')
    fb=sys.argv[2] if len(sys.argv)>2 else os.path.join(PHASE,'data','human_annotation','subham-labels.json')
    out=sys.argv[3] if len(sys.argv)>3 else os.path.join(PHASE,'results','human_annotation','comparison.html')
    nameA=os.path.splitext(os.path.basename(fa))[0]
    nameB=os.path.splitext(os.path.basename(fb))[0]
    A=flatten(fa); B=flatten(fb)
    common=[s for s in A if s in B]
    esc=html.escape

    # --- per-criterion stats ---
    stat_rows=[]
    for c in CRIT:
        pairs=[(A[s].get(c,''),B[s].get(c,'')) for s in common
               if A[s].get(c,'')!='' and B[s].get(c,'')!='']
        po,k=kappa(pairs)
        ps=f"{po*100:.0f}%" if po is not None else '—'
        ks=f"{k:.2f}" if isinstance(k,float) else '—'
        if po is None: note=''
        elif k is None: note='single value — read %'
        elif k>=0.6: note='solid'
        elif po is not None and po>=0.85 and k<0.2: note='skewed — read %'
        elif k<=0: note='inconsistent / noise'
        else: note='moderate'
        rk='good' if (isinstance(k,float) and k>=0.6) else ('warn' if (isinstance(k,float) and k<0.2 and (po or 0)<0.85) else '')
        stat_rows.append(f"<tr class='{rk}'><td class='c'>{c}</td><td>{len(pairs)}</td><td>{ps}</td><td>{ks}</td><td>{note}</td></tr>")

    # --- per-sample cards ---
    rows=[]; total_disagree=0
    for sid in common:
        a,b=A[sid],B[sid]; data=a['_data']; card_dis=0; crit_rows=[]
        for c in CRIT:
            va,vb=a.get(c,''),b.get(c,''); dis = va!=vb and (va or vb)
            if dis: card_dis+=1
            crit_rows.append(f"<tr class='{'dis' if dis else ''}'><td class='c'>{c}</td><td>{esc(va) or '—'}</td><td>{esc(vb) or '—'}</td></tr>")
        total_disagree+=card_dis
        dlg=(f"<details><summary>dialogue</summary><div class='dlg'><b>STORY</b><br>{esc(data.get('story',''))}<br><br>"
             f"<b>PRIORS</b><br>{esc(data.get('priors',''))}<br><br><b>QUERY</b><br>{esc(data.get('query',''))}<br><br>"
             f"<b>CLARIFICATION</b><br>{esc(data.get('clarification',''))}<br><br>"
             f"<b>BRANCHES</b><br>{esc(data.get('branches','')).replace(chr(10),'<br>')}</div></details>")
        notes=''
        if a['notes'] or b['notes']:
            notes=(f"<div class='notes'><b>{esc(nameA)} note:</b> {esc(a['notes']) or '—'}<br>"
                   f"<b>{esc(nameB)} note:</b> {esc(b['notes']) or '—'}</div>")
        rows.append(f"""<div class='card' data-dis='{card_dis}'><div class='hd'><span class='sid'>{esc(sid)}</span>
          <span class='rel'>{esc(data.get('relation',''))}</span><span class='badge'>{card_dis} diff</span></div>
          <div class='q'>{esc(data.get('query',''))}</div>
          <table><thead><tr><th>criterion</th><th>{esc(nameA)}</th><th>{esc(nameB)}</th></tr></thead>
          <tbody>{''.join(crit_rows)}</tbody></table>{notes}{dlg}</div>""")

    htmldoc=f"""<!doctype html><meta charset=utf-8><title>Annotation comparison</title><style>
body{{font-family:-apple-system,Segoe UI,Roboto,Arial;margin:24px;background:#f6f7f9;color:#1a1a1a}}
h1{{font-size:20px}} h2{{font-size:16px;margin:18px 0 8px}}
.sum{{background:#fff;border:1px solid #e3e6ec;border-radius:8px;padding:12px 16px;margin-bottom:16px}}
.stat{{border-collapse:collapse;font-size:14px;margin:6px 0}} .stat th,.stat td{{border:1px solid #e3e6ec;padding:4px 14px;text-align:left}}
.stat th{{background:#eef2f8}} .stat td.c{{font-family:Consolas,monospace;color:#555;font-weight:700}}
.stat tr.good td{{background:#e9f5ec}} .stat tr.warn td{{background:#fdf3e0}}
.legend{{font-size:13px;color:#444;background:#fbfbf4;border-left:3px solid #d9a23b;padding:8px 12px;margin:8px 0}}
.card{{background:#fff;border:1px solid #e3e6ec;border-radius:10px;padding:12px 16px;margin:14px 0}}
.hd{{display:flex;gap:12px;align-items:center;margin-bottom:4px}}
.sid{{font-family:Consolas,monospace;font-size:12px;color:#444}} .rel{{font-weight:700;color:#2E5AAC}}
.badge{{margin-left:auto;font-size:12px;font-weight:700;padding:2px 8px;border-radius:10px;background:#eef0f3;color:#555}}
.card[data-dis='0'] .badge{{background:#e7f3ea;color:#2e7d4f}}
.q{{font-weight:600;margin:6px 0 10px}}
.card table{{border-collapse:collapse;font-size:14px}} .card th,.card td{{border:1px solid #e3e6ec;padding:4px 12px;text-align:left}}
.card th{{background:#eef2f8}} td.c{{font-family:Consolas,monospace;color:#555}}
tr.dis td{{background:#fde8e8}} tr.dis td.c{{background:#fbdcdc;font-weight:700}}
.notes{{margin:8px 0;font-size:13px;background:#fbfbf4;border-left:3px solid #d9a23b;padding:6px 10px}}
details{{margin-top:8px}} summary{{cursor:pointer;color:#2E5AAC;font-size:13px}}
.dlg{{white-space:pre-wrap;font-size:13px;background:#fafbfd;border:1px solid #eee;border-radius:6px;padding:8px;margin-top:6px}}
</style>
<h1>Annotation comparison &mdash; {esc(nameA)} vs {esc(nameB)}</h1>
<div class='sum'>Common samples: <b>{len(common)}</b> &nbsp;|&nbsp; total criterion disagreements: <b>{total_disagree}</b>
<h2>Per-criterion agreement</h2>
<table class='stat'><thead><tr><th>criterion</th><th>n</th><th>agree%</th><th>kappa</th><th>reading</th></tr></thead>
<tbody>{''.join(stat_rows)}</tbody></table>
<div class='legend'><b>How to read:</b> high % + high kappa = solid agreement. High % + kappa near 0 = <i>skewed</i>
(one value dominates, so chance already explains the agreement) &mdash; trust the %. Low % + kappa near 0 = <i>genuinely
inconsistent</i> &mdash; align the rubric here. Negative kappa at this sample size is usually noise. &ldquo;single value&rdquo;
means everyone picked the same option, so kappa can&rsquo;t be computed &mdash; read the %.</div>
<label><input type=checkbox onclick="document.body.classList.toggle('hideagree',this.checked)"> show only samples with disagreements</label></div>
<style>body.hideagree .card[data-dis='0']{{display:none}}</style>
{''.join(rows)}"""
    open(out,'w',encoding='utf-8').write(htmldoc)
    print(f"common samples: {len(common)} | total disagreements: {total_disagree}")
    print(f"wrote {os.path.abspath(out)}")

if __name__=='__main__': main()
