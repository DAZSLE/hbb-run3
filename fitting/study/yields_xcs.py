"""H->bb signal in pass-bb, 108-143 GeV, 350-450 vs 450-1200 categories; 4-body TXbbcc, trigger SF applied. Counting S/sqrt(B) per mass bin."""
import numpy as np, uproot
def run(f, tag):
    u = uproot.open(f); K = set(u.keys(cycle=False)); procs = sorted({k.split("_pt1_")[1][:-8] for k in K if k.startswith("ggf_pass_bb_pt1_") and k.endswith("_nominal")})
    SIG = [p for p in ("ggFbb", "VBFbb", "WHbb", "ZHbb", "ttH") if p in procs]; BK = [p for p in ("QCD", "ttbar", "singlet", "Wjets", "Zjets", "VV") if p in procs]
    def h(c, p):
        k = f"{c}_pass_bb_{'mjj1' if 'vbf' in c else 'pt1'}_{p}_nominal"; return u[k].values() if k in K else np.zeros(23)
    e = np.linspace(59, 220, 24); w = (e[:-1] >= 107.9) & (e[1:] <= 143.1); S, Z = {}, {}
    for c in ("ggf", "vh", "vbf", "ggf350", "vh350", "vbf350"):
        s = sum(h(c, p) for p in SIG)[w]; b = sum(h(c, p) for p in BK)[w]; S[c] = s.sum(); Z[c] = (s**2 / np.maximum(b, 1e-9)).sum()
    lo = sum(v for k, v in S.items() if "350" in k); hi = sum(v for k, v in S.items() if "350" not in k); zh = sum(v for k, v in Z.items() if "350" not in k); za = sum(Z.values())
    print(tag, "signals", SIG, {k: round(float(v), 1) for k, v in S.items()}); print(f"   350-450 {lo:.0f}, >=450 {hi:.0f}, total/>=450 = x{(lo+hi)/hi:.2f}; S/sqrtB {zh**.5:.2f} -> {za**.5:.2f} (x{(za/zh)**.5:.2f})")
run("results_main_aug18_xcs_bin350_fail04/26Aug18/fitting_2024_msd.root", "NEW (4-body, SF)")
run("/uscms_data/d3/zzhao2/hbb-run3-cat/fitting/results_bin350_fail04/26Aug18/fitting_2024_msd.root", "OLD (3-body, no SF)")
