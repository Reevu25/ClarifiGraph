#!/usr/bin/env python3
"""Per-criterion agreement: raw % and Cohen's kappa (nominal, NA treated as a
category). No external dependencies. Joins on sample_id.
Usage: python agreement.py fileA.json fileB.json [out.csv]"""
import json, sys, os
from collections import Counter

CRIT=['a1','a2','b1','c1a','c1b','c2','c3','c4','d1','d2','d3','e1a','e1b']
PHASE=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..'))

def flatten(path):
    d=json.load(open(path,encoding='utf-8')); out={}
    for it in d:
        sid=it.get('data',{}).get('sample_id'); anns=it.get('annotations') or []
        if not sid or not anns: continue
        rec={}
        for r in anns[0].get('result',[]):
            fn=r.get('from_name'); ch=r.get('value',{}).get('choices',[])
            if fn in CRIT: rec[fn]=ch[0] if ch else ''
        out[sid]=rec
    return out

def kappa(pairs):
    """pairs: list of (a,b). NA is just a label. Returns (po, k or None)."""
    n=len(pairs)
    if n==0: return None,None
    po=sum(1 for a,b in pairs if a==b)/n
    ca=Counter(a for a,_ in pairs); cb=Counter(b for _,b in pairs)
    cats=set(ca)|set(cb)
    pe=sum((ca.get(k,0)/n)*(cb.get(k,0)/n) for k in cats)
    if abs(1-pe)<1e-12: return po,None   # undefined (only one category)
    return po,(po-pe)/(1-pe)

def main():
    fa=sys.argv[1] if len(sys.argv)>1 else os.path.join(PHASE,'data','human_annotation','reevu-labels.json')
    fb=sys.argv[2] if len(sys.argv)>2 else os.path.join(PHASE,'data','human_annotation','subham-labels.json')
    out=sys.argv[3] if len(sys.argv)>3 else os.path.join(PHASE,'results','human_annotation','agreement_reevu_vs_subham.csv')
    A=flatten(fa); B=flatten(fb)
    common=[s for s in A if s in B]
    print(f"common samples: {len(common)}\n")
    print(f"{'crit':5}{'n':>4}{'agree%':>9}{'kappa':>9}   note")
    print('-'*54)
    lines=['criterion,n,raw_agreement,cohens_kappa,note']
    for c in CRIT:
        pairs=[(A[s].get(c,''),B[s].get(c,'')) for s in common
               if A[s].get(c,'')!='' and B[s].get(c,'')!='']  # skip if either unanswered
        po,k=kappa(pairs)
        note=''
        if po is None: note='no data'
        elif k is None: note='kappa undefined (single category)'
        ks=f"{k:.2f}" if isinstance(k,float) else '—'
        ps=f"{po*100:.0f}%" if po is not None else '—'
        print(f"{c:5}{len(pairs):>4}{ps:>9}{ks:>9}   {note}")
        lines.append(f"{c},{len(pairs)},{round(po,2) if po is not None else ''},{round(k,2) if isinstance(k,float) else ''},{note}")
    open(out,'w').write('\n'.join(lines))
    print(f"\nwrote {os.path.abspath(out)}")
    print("\nNote: with a small overlap, kappa is directional. Criteria where both annotators")
    print("almost always pick the same single value show 'undefined' even at 100% agreement —")
    print("read the raw % there instead.")

if __name__=='__main__': main()
