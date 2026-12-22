"""Add JES/JER/UES templates: new nominal x (varied/nominal yield) of the same process from the 3-body histograms (Nov 26Aug18 run,
main categories without fail floor; Dec 13 run for the 350 categories and the two-bin muon CR). Stopgap: variation skims have no PXcs."""
import uproot, numpy as np
C="/uscms_data/d3/zzhao2/hbb-run3-cat/fitting/results_bin350/26Aug18/fitting_2024_msd.root"; D="results_main_aug18_bin350_fail04_tsf/26Aug18/fitting_2024_msd.root"
a,b,c,d=(uproot.open(f) for f in ("results_main_aug18_xcs_bin350/26Aug18/fitting_2024_msd.root","results_main_aug18_xcs_bin350_fail04/26Aug18/fitting_2024_msd.root",C,D))
want=lambda k:"_inclusive_" not in k and "_pass_pt" not in k and "_pass_mjj" not in k; V=[s+x for s in("JES","JER","UES") for x in("Up","Down")]; r=[]; n=0; none=0
def tot(f,k): return float(f[k].values().sum())
with uproot.recreate("matrix/templates/fitting_2024_msd.root") as o:
    for f,sel in ((a,lambda k:not k.split("_")[0].endswith("350")),(b,lambda k:k.split("_")[0].endswith("350"))):
        for k in f.keys(cycle=False):
            if not(sel(k) and want(k)): continue
            h=f[k]; o[k]=h; n+=1
            if not k.endswith("_nominal") or "data" in k.lower(): continue
            old=d if k.startswith("mucr") or "350" in k.split("_")[0] else c; x0=tot(old,k) if k in old else 0
            v,e=h.to_numpy()
            for s in V:
                q=k[:-7]+s; f1=tot(old,q)/x0 if x0>0 and q in old else 1.0; none+=not(x0>0 and q in old); f1=min(max(f1,1/1.5),1.5); o[q]=(v*f1,e); n+=1
                if v.sum()>50: r.append((abs(f1-1),q,f1))
r.sort(reverse=True); print("written",n,"no old template (set to 1):",none); print("largest effects, yields > 50:",[(q,round(x,3)) for _,q,x in r[:5]]); print("median |effect| %.3f"%np.median([x[0] for x in r]))
