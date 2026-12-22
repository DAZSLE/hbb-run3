"""Muon CR top parameters in four pT bins (stat. only), same definitions as mucr_consistency.py, plus chi2 of a common value."""
import numpy as np, uproot
from math import erfc, sqrt
u = uproot.open("results_main_aug18_xcs_mucr4/26Aug18/fitting_2024_msd.root"); keys = set(u.keys(cycle=False))
rng = np.random.default_rng(1); BK = ["QCD", "Wjets", "Zjetsbb", "Zjetsc", "Zjetslight"]; TOP = ["ttbar", "singlet"]; R = ("pass_bb", "pass_cc", "fail")
def y(p, r, i):
    k = f"mucr_{r}_pt{i}_{p}_nominal"
    if k not in keys: return np.zeros(2)
    h = u[k]; return np.array([h.values().sum(), h.variances().sum()], float)
def solve(d, b, t):
    s = [d[j] - b[j] for j in range(3)]; sp, tp = s[0] + s[1], t[0] + t[1]
    return np.array([(sp + s[2]) / (tp + t[2]), (sp / (sp + s[2])) / (tp / (tp + t[2])), (s[0] / sp) / (t[0] / tp)])
out = []
for i, lab in enumerate(("350-400", "400-450", "450-550", "550-1200"), 1):
    D = [y("Muondata", r, i)[0] for r in R]; B = [sum(y(p, r, i) for p in BK) for r in R]; T = [sum(y(p, r, i) for p in TOP) for r in R]
    c = solve(D, [b[0] for b in B], [t[0] for t in T]); n = 20000
    e = solve([rng.poisson(d, n) for d in D], [rng.normal(b[0], b[1] ** .5, n) for b in B], [rng.normal(t[0], t[1] ** .5, n) for t in T]).std(axis=1)
    out.append((c, e)); print(f"{lab:9s} data {[int(d) for d in D]}  norm {c[0]:.3f}+-{e[0]:.3f}  eff {c[1]:.3f}+-{e[1]:.3f}  BC {c[2]:.3f}+-{e[2]:.3f}")
def p3(x): return erfc(sqrt(x / 2)) + sqrt(2 * x / np.pi) * np.exp(-x / 2)   # chi2 survival function, 3 dof
for j, nme in enumerate(("norm", "eff", "BC")):
    v = np.array([o[0][j] for o in out]); e = np.array([o[1][j] for o in out]); w = 1 / e**2; m = (v * w).sum() / w.sum(); x = (((v - m) / e) ** 2).sum()
    print(f"{nme}: common value {m:.3f}+-{w.sum()**-.5:.3f}, chi2 {x:.1f}/3, p = {p3(x):.3f}")
