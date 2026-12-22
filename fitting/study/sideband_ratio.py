"""ggf350: (pass/fail in data, non-QCD MC subtracted) / (pass/fail in QCD MC) per mass bin. Pass data in 108-143 GeV are NOT read out (blinded)."""
import numpy as np, uproot
u=uproot.open("results_main_aug18_xcs_bin350_fail04/26Aug18/fitting_2024_msd.root"); K=set(u.keys(cycle=False)); e=np.linspace(59,220,24); m=.5*(e[1:]+e[:-1]); rho=2*np.log(m/380)
sb=(e[1:]<=108.1)|(e[:-1]>=142.9); BK=["ttbar","singlet","Wjets","Zjets","VV","EWKW","EWKZ","Wgamma","Zgamma","GJets"]
def h(r,p):
    k=f"ggf350_{r}_pt1_{p}_nominal"; return (u[k].values().astype(float),u[k].variances().astype(float)) if k in K else (np.zeros(23),np.zeros(23))
def chi(y,s,o):  # weighted polynomial of order o in rho
    X=np.vander(rho[y[1]],o+1); W=1/s**2; c=np.linalg.solve(X.T@(X*W[:,None]),X.T@(W*y[0])); return (((y[0]-X@c)/s)**2).sum(),len(s)-o-1
for r in ("pass_bb","pass_cc"):
    P,F=(np.where(sb,h(r,"Jetdata")[0],np.nan),h("fail","Jetdata")[0]); bP,bF=(sum(h(x,p)[0] for p in BK) for x in (r,"fail")); (qP,vP),(qF,vF)=h(r,"QCD"),h("fail","QCD")
    N,D=P-bP,F-bF; R=(N/D)/(qP/qF); sd=np.sqrt(P/N**2+F/D**2); sm=np.sqrt(vP/qP**2+vF/qF**2); s=R*np.hypot(sd,sm)
    use=sb&(rho<=-2.0); w=1/s[use]**2; nrm=(R[use]*w).sum()/w.sum(); print(f"== {r}: normalised to the sidebands inside rho<-2.0 (factor {nrm:.3f})")
    for i in range(17): print(f"  {e[i]:.0f}-{e[i+1]:.0f} rho {rho[i]:.2f}: "+(f"{R[i]/nrm:.3f} +- {s[i]/nrm:.3f} (data {R[i]*sd[i]/nrm:.3f}, MC {R[i]*sm[i]/nrm:.3f})" if sb[i] else "blinded"))
    for lab,cut in (("rho<-2.0",-2.0),("rho<-1.9",-1.9),("rho<-1.8",-1.8),("rho<-1.6",-1.6)):
        q=sb&(rho<=cut); print(f"  {lab}: "+", ".join(f"order {o}: chi2/ndf {a:.1f}/{b}" for o in (0,1,2) for a,b in [chi((R[q]/nrm,q),s[q]/nrm,o)]))
