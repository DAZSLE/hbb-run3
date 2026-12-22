"""Independent check of the TF_MC uncertainties: maximum-likelihood fit of pass/(pass+fail) with a 2nd-order Bernstein TF in rho, repeated on
templates fluctuated within their MC statistical uncertainty (sumw2). With the fail bins free this is the same likelihood as in make_datacards.py."""
import re, numpy as np, uproot
u=uproot.open("results_main_aug18_xcs_bin350_fail04/26Aug18/fitting_2024_msd.root"); rng=np.random.default_rng(3); e=np.linspace(59,220,24); m=.5*(e[1:]+e[:-1])
def fit(p,f,B,R):                       # p,f: (toys,bins); Newton steps on the 3 coefficients
    a=np.ones((len(p),3))
    for _ in range(60):
        t=np.maximum(a@B.T,1e-6); r=R*t; g=(p/t-(p+f)*R/(1+r))@B; w=(p/t**2-(p+f)*R**2/(1+r)**2); w=np.maximum(w,(p+f)*R/(t*(1+r)**2)*.2)
        H=np.einsum("ti,ij,ik->tjk",w,B,B); a=np.clip(a+np.linalg.solve(H,g[...,None])[...,0],0,10)
    return a
for c in ("ggf350","vh350","vbf350"):
    for r in ("bb","cc"):
        ax="mjj1" if "vbf" in c else "pt1"; hp,hf=u[f"{c}_pass_{r}_{ax}_QCD_nominal"],u[f"{c}_fail_{ax}_QCD_nominal"]; rho=2*np.log(m/380); ok=rho<=-2.0
        x=(rho[ok]+3.7)/1.7; B=np.stack([(1-x)**2,2*x*(1-x),x**2],1); p,f=hp.values()[ok],hf.values()[ok]; R=hp.values().sum()/hf.values().sum()
        n=3000; P=np.maximum(rng.normal(p,hp.variances()[ok]**.5,(n,len(p))),1e-3); F=np.maximum(rng.normal(f,hf.variances()[ok]**.5,(n,len(f))),1e-3)
        a0=fit(p[None],f[None],B,R)[0]; s=fit(P,F,B,R).std(0)
        L=[l for l in open(f"fittable/mk/log_1e-4_ftm20_{c}_{r}.txt") if l.startswith("[EPS]") and "TF=" in l][-1]; v=[tuple(map(float,q.split("+-"))) for q in re.findall(r"\S+\+-\S+",L)]
        print(f"{c}_{r}: RooFit "+" ".join(f"{q[0]:.3f}+-{q[1]:.3f}" for q in v)+" | toys "+" ".join(f"{i:.3f}+-{j:.3f}" for i,j in zip(a0,s))+" | ratio of uncertainties "+" ".join(f"{q[1]/j:.2f}" for q,j in zip(v,s)))
