"""Normalisation part of the event weight, median |weight|/|genWeight|-like factor, per dataset and variation, relative to nominal: w2.py [datasets...]"""
import sys, glob, os, time, numpy as np, pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
B="/eos/uscms/store/group/lpchbbrun3/lzygala/26Dec08_v15/2024/"; R="signal-ggf-BDT"
def rd(d,v,p):
    for i in range(4):
        try:
            f=f"{B}{d}/parquet/{v}/{R}/{p}"; s=pq.read_schema(f).names; t=pq.read_table(f,columns=[c for c in ("weight","genWeight","FatJet0_pt") if c in s]); return {c:t[c].to_numpy() for c in t.column_names}
        except OSError: time.sleep(1+i)
def one(d):
    vs=sorted(x for x in os.listdir(B+d+"/parquet") if x=="nominal" or x[:3] in("JES","JER","UES")); vs.remove("nominal")
    P=None
    for p in sorted(os.listdir(f"{B}{d}/parquet/nominal/{R}")):
        n=rd(d,"nominal",p)
        if n is not None and len(n["weight"])>200: P=p; break
    if P is None: return f"{d}: no usable nominal file"
    q=lambda x: np.median(np.abs(x["weight"]/x["genWeight"])) if "genWeight" in x else np.median(np.abs(x["weight"]))
    o=[]; x=None
    for v in vs:
        if not os.path.exists(f"{B}{d}/parquet/{v}/{R}/{P}"): continue
        x=rd(d,v,P)
        if x is None or not len(x["weight"]): continue
        r=q(x)/q(n); 
        if abs(r-1)>.05: o.append(f"{v} {r:.4f} (rows {len(x['weight'])/len(n['weight']):.3f})")
    return f"{d} {P} genWeight stored in shifted: {'genWeight' in (x or {})}; {len(vs)} variations; off: {o or 'none'}"
D=sys.argv[1:] or [d for d in sorted(os.listdir(B)) if d[:3] not in("Jet","Muo","EGa") and os.path.isdir(f"{B}{d}/parquet/nominal/{R}") and len(os.listdir(B+d+"/parquet"))>5]
with ThreadPoolExecutor(6) as ex:
    for l in ex.map(one,D): print(l,flush=True)
