"""Jet-trigger scale factors, their uncertainties and the signal trigger efficiency from the records.

  python measure_sf.py --records jobs/<tag>/records --out-dir results             all years
  python measure_sf.py --records jobs/<tag>/records --out-dir results --years 2024
  python measure_sf.py --records jobs/<tag>/records --out-dir results --signal    signal efficiency

SF = eff(data) / eff(simulation) of the jet-trigger OR, for events with a reference muon trigger and
offline muon pT > 55, in bins of candidate-jet pT and TXbb = Xbb / (Xbb + QCD).
  nominal  QCD mu-enriched region
  stat     statistical, data and simulation
  sample   |SF(QCD mu) - SF(tight ttbar)|
  corr     |1 - alpha|, alpha = eff(jet) eff(muon) / eff(jet and muon) in the QCD simulation
  JES      change of the SF when the simulated jet pT is shifted by each regrouped JES source. Not in
           the total: to be varied together with the same source in the analysis.

Output per year in <out-dir>: sf_<year>.csv, per_trigger_<year>.csv, per_era_<year>.csv and
efficiency_<year>.png. export_json.py turns the sf_*.csv files into the correctionlib file.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import config as cfg
import correctionlib
import numpy as np
from coffea import util

COLUMNS = [
    "lead_pt",
    "lead_msd",
    "cand_pt",
    "cand_eta",
    "cand_msd",
    "score",
    "xbb",
    "xcc",
    "weight",
]
CATEGORIES = list(cfg.TXBB_BINS)


# ---------------------------------------------------------------- input
def read(args):
    """{dataset: (columns after the common selection, n_input, sumw)} of one record file"""
    path, triggers, signal = args
    data = util.load(str(path))
    legs = data.pop("__meta__")["legs"]
    missing = [t for t in triggers if t not in legs]
    if missing:
        raise RuntimeError(f"{path}: {missing} not stored in the records")
    out = {}
    for name, d in data.items():
        c = d["columns"]
        if not c:
            out[name] = ({}, d["n_input"], d["sumw"])
            continue
        keep = np.ones(len(c["weight"]), dtype=bool) if signal else c["mu_pt"] > cfg.MUON_PT_MIN
        x = {k: np.asarray(c[k], dtype=np.float64)[keep] for k in COLUMNS if k in c}
        bits = np.asarray(c["sig_bits"]).astype(np.int64)[keep]
        x["legs"] = np.stack([(bits >> legs.index(t)) & 1 for t in triggers], axis=1).astype(bool)
        if not signal:
            x["ref"] = np.asarray(c["ref_bits"])[keep] > 0
        if "tt_btag" in c:
            x["tight"] = (
                np.asarray(c["tt_lepveto"]).astype(bool) & np.asarray(c["tt_btag"]).astype(bool)
            )[keep]
        out[name] = (x, d["n_input"], d["sumw"])
    return out


def load(records, region, year, triggers):
    """{dataset: columns} with the total number of input events and sum of weights"""
    folder = Path(records) / region / year
    files = sorted(folder.glob("*.coffea"))
    if not files:
        raise FileNotFoundError(f"no records in {folder}")
    check_complete(records, region, year, files)
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(read, [(f, triggers, region == "signal") for f in files]))
    out = {}
    for name in sorted({n for p in parts for n in p}):
        mine = [p[name] for p in parts if name in p]
        filled = [m[0] for m in mine if m[0]]
        if filled:
            x = {k: np.concatenate([f[k] for f in filled]) for k in filled[0]}
            x["pass"] = x["legs"].any(axis=1)
            qcd = (x["xbb"] + x["xcc"]) * (1.0 / np.clip(x["score"], 1e-9, None) - 1.0)
            x["txbb"] = np.where(
                x["score"] > 0, x["xbb"] / np.clip(x["xbb"] + qcd, 1e-12, None), -1.0
            )
            out[name] = (x, sum(m[1] for m in mine), sum(m[2] for m in mine))
    return out


def check_complete(records, region, year, files):
    """Compare with the job list, if it is next to the records."""
    path = Path(records).parent / "jobs.json"
    if path.exists():
        want = {
            k
            for k, j in json.loads(path.read_text()).items()
            if (j["region"], j["year"]) == (region, year)
        }
        missing = want - {f.stem for f in files}
        if missing:
            raise RuntimeError(
                f"{len(missing)} of {len(want)} jobs missing for {region} {year}, e.g. {min(missing)}"
            )


def join(parts):
    parts = list(parts)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def load_region(records, region, year, triggers):
    """(data, simulation); the QCD bins are weighted with xsec / processed events (genWeight = 1)."""
    sets = load(records, region, year, triggers)
    data = []
    for name, (x, _, _) in sets.items():
        if name.startswith("Muon"):
            x["era"] = np.full(len(x["weight"]), re.search(r"Run(\d{4}[A-Z])", name).group(1))
            data.append(x)
    data = join(data)
    if region == "ttbar":
        return data, sets[cfg.TTBAR][0]
    sim = []
    for name, (x, n_input, _) in sets.items():
        if name.startswith("QCD_MuEnriched_"):
            label = name.replace("QCD_MuEnriched_", "")
            x["weight"] = x["weight"] * cfg.QCD_XSEC[label] / n_input
            x["high_pt"] = np.full(len(x["weight"]), label not in cfg.QCD_DROP_HIGH_PT)
            sim.append(x)
    return data, join(sim)


# ---------------------------------------------------------------- efficiencies
def efficiency(x, den, num):
    """Weighted efficiency; binomial uncertainty with the effective number of events."""
    w = x["weight"][den]
    total = w.sum()
    if total <= 0:
        return np.nan, np.nan, 0.0
    eff = w[num[den]].sum() / total
    n = total**2 / (w**2).sum()
    return eff, np.sqrt(max(eff * (1 - eff), 1.0 / n) / n), n


def scale_factor(data, sim, den_data, den_sim, num="pass"):
    num_data, num_sim = (x["pass"] if num == "pass" else x["legs"][:, num] for x in (data, sim))
    ed, ud, n_data = efficiency(data, den_data, num_data)
    em, um, n_sim = efficiency(sim, den_sim, num_sim)
    sf = ed / em if em > 0 else np.nan
    return {
        "sf": sf,
        "stat": sf * np.hypot(ud / ed, um / em) if ed > 0 and em > 0 else np.nan,
        "eff_data": ed,
        "eff_sim": em,
        "n_data": n_data,
        "neff_sim": n_sim,
    }


def in_txbb(x, cat):
    lo, hi = cfg.TXBB_BINS[cat]
    return (x["txbb"] >= lo) & ((x["txbb"] < hi) | (hi == 1.0))


def in_pt(x, lo, hi, scale=1.0):
    """Kinematic selection of one pT bin.

    350-450  pT and mSD of the candidate jet
    450-1200 also the leading jet in the same window (AN definition), and without the QCD pT-hat bin
             that contributes only a few events with very large weights
    """
    m_lo, m_hi = cfg.MSD
    pt, msd = x["cand_pt"] * scale, x["cand_msd"]
    if lo < 450:
        return (pt >= lo) & (pt < hi) & (msd >= m_lo) & (msd < m_hi)
    lead_pt, lead_msd = x["lead_pt"] * scale, x["lead_msd"]
    out = (
        (pt > lo)
        & (msd > m_lo)
        & (lead_pt >= lo)
        & (lead_pt < hi)
        & (lead_msd >= m_lo)
        & (lead_msd < m_hi)
    )
    return out & x["high_pt"] if "high_pt" in x else out


def alpha(sim, cat, lo, hi):
    """Correlation of the jet and muon triggers, in simulation without the reference requirement"""
    msd = sim["cand_msd"] if lo < 450 else sim["lead_msd"]
    den = in_txbb(sim, cat) & (sim["cand_pt"] >= lo) & (sim["cand_pt"] < hi)
    den &= (msd >= cfg.MSD[0]) & (msd < cfg.MSD[1])
    jet, ref = (efficiency(sim, den, sim[k])[0] for k in ("pass", "ref"))
    return jet * ref / efficiency(sim, den, sim["pass"] & sim["ref"])[0]


# ---------------------------------------------------------------- jet energy scale
def jes_shifts(sim, year, eta_template):
    """{name: pT scale per event} for each regrouped source of the analysis and the total"""
    cset = correctionlib.CorrectionSet.from_file(str(cfg.jme_json("fatJet_jerc", year)))
    common = ["FlavorQCD", "RelativeBal", "Absolute", "BBEC1", "EC2", "HF"]
    per_year = ["RelativeSample", "Absolute", "BBEC1", "EC2", "HF"]
    sources = {f"JESRegrouped{s}": f"Regrouped_{s}" for s in common}
    sources |= {f"JESRegrouped{s}{year[:4]}": f"Regrouped_{s}_{year}" for s in per_year}
    sources["JES"] = "Total"
    pt, eta = sim["cand_pt"], sim.get("cand_eta")
    if eta is None:  # records made before cand_eta was stored
        if eta_template is None:
            raise RuntimeError("the records have no cand_eta: rerun them or give --eta-template")
        rng, t = np.random.default_rng(20261223), np.load(eta_template)
        eta = np.where(pt < 450, rng.choice(t["lo"], len(pt)), rng.choice(t["hi"], len(pt)))
    x = {"JetPt": pt, "JetEta": eta.astype(np.float64)}
    out = {}
    for name, source in sources.items():
        c = cset[f"{cfg.JEC_TAG[year]}_MC_{source}_AK8PFPuppi"]
        unc = c.evaluate(*[x[i.name] for i in c.inputs])
        out[f"{name}Up"], out[f"{name}Down"] = 1.0 + unc, 1.0 - unc
    return out


# ---------------------------------------------------------------- measurement
def measure(records, year, out_dir, triggers, eta_template):
    data, qcd = load_region(records, "qcdmu", year, triggers)
    tt_data, tt = load_region(records, "ttbar", year, triggers)
    shifts = jes_shifts(qcd, year, eta_template)

    rows, legs, eras = [], [], []
    for lo, hi in cfg.PT_BINS:
        for cat in CATEGORIES:
            base = {"year": year, "pt_lo": lo, "pt_hi": hi, "category": cat}
            den_d = data["ref"] & in_txbb(data, cat) & in_pt(data, lo, hi)
            no_pt = qcd["ref"] & in_txbb(qcd, cat)
            den_s = no_pt & in_pt(qcd, lo, hi)
            nominal = scale_factor(data, qcd, den_d, den_s)
            tight = [
                x["ref"] & x["tight"] & in_txbb(x, cat) & in_pt(x, lo, hi) for x in (tt_data, tt)
            ]
            ttbar = scale_factor(tt_data, tt, *tight)
            a = alpha(qcd, cat, lo, hi)
            row = base | nominal
            row |= {"sf_ttbar": ttbar["sf"], "stat_ttbar": ttbar["stat"], "alpha": a}
            row |= {"sample": abs(nominal["sf"] - ttbar["sf"]), "corr": abs(1 - a)}
            row["total"] = np.sqrt(row["stat"] ** 2 + row["sample"] ** 2 + row["corr"] ** 2)
            for name, scale in shifts.items():
                eff = efficiency(qcd, no_pt & in_pt(qcd, lo, hi, scale), qcd["pass"])[0]
                row[name] = nominal["eff_sim"] / eff - 1
            rows.append(row)
            for i, t in enumerate(triggers):
                legs.append(base | {"trigger": t} | scale_factor(data, qcd, den_d, den_s, num=i))
            for era in np.unique(data["era"]):
                eras.append(
                    base
                    | {"era": era}
                    | scale_factor(data, qcd, den_d & (data["era"] == era), den_s)
                )
            print(
                f"{year:9}{lo:.0f}-{hi:<5.0f}{cat:12} SF {row['sf']:.4f}  stat {row['stat']:.4f}  sample {row['sample']:.4f}"
                f"  corr {row['corr']:.4f}  total {row['total']:.4f}  JES {row['JESUp']:+.4f} {row['JESDown']:+.4f}",
                flush=True,
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in (("sf", rows), ("per_trigger", legs), ("per_era", eras)):
        write_csv(out_dir / f"{name}_{year}.csv", table)
    plot(data, qcd, year, out_dir / f"efficiency_{year}.png")


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot(data, sim, year, path):
    """OR efficiency and SF as a function of the candidate-jet pT, mSD and TXbb"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kin = [
        (x["cand_pt"] >= 350) & (x["cand_pt"] < 1200) & (x["cand_msd"] < cfg.MSD[1]) & x["ref"]
        for x in (data, sim)
    ]
    variables = {
        "cand_pt": ([350, 400, 450, 500, 550, 600, 700, 850, 1200], "Candidate-jet $p_T$ [GeV]"),
        "cand_msd": ([40, 60, 90, 120, 160, 220, 300], "Candidate-jet $m_{SD}$ [GeV]"),
        "txbb": ([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0], "Candidate-jet TXbb"),
    }
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.5), sharex="col", height_ratios=[2, 1])
    for (top, bottom), (var, (edges, label)) in zip(axes.T, variables.items()):
        points = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = [k & (x[var] >= lo) & (x[var] < hi) for k, x in zip(kin, (data, sim))]
            points.append(
                [
                    *efficiency(data, sel[0], data["pass"])[:2],
                    *efficiency(sim, sel[1], sim["pass"])[:2],
                ]
            )
        ed, ud, em, um = np.array(points).T
        edges = np.array(edges)
        x, xerr = (edges[1:] + edges[:-1]) / 2, (edges[1:] - edges[:-1]) / 2
        top.errorbar(x, ed, ud, xerr, fmt="o", ms=5, color="black", label="Data")
        top.errorbar(x, em, um, xerr, fmt="s", ms=5, color="#2a78d6", label=r"QCD $\mu$-enriched")
        bottom.errorbar(
            x, ed / em, ed / em * np.hypot(ud / ed, um / em), xerr, fmt="o", ms=5, color="black"
        )
        bottom.axhline(1, color="gray", ls="--", lw=1)
        bottom.set(xlabel=label, ylim=(0.8, 1.2))
        top.set_ylim(0, 1.1)
    axes[0][0].set(
        ylabel="Trigger efficiency", title=f"{year}, non-isolated-muon region, $p_T$ 350–1200 GeV"
    )
    axes[1][0].set_ylabel("Data / simulation")
    axes[0][0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- signal
def signal_efficiency(records, year, out_dir, triggers):
    """OR efficiency in signal simulation, without a muon or a leading-jet requirement"""
    sets, wp, rows = load(records, "signal", year, triggers), cfg.TXBBCC_WP, []
    for signal, samples in cfg.signal_samples(year).items():
        for name in samples:
            x, _, sumw = sets[name]
            # single samples: unweighted events; VH: xsec x genWeight / sum of weights
            x["weight"] = (
                x["weight"] * cfg.VH_XSEC[name] / sumw
                if signal == "VH"
                else np.ones(len(x["weight"]))
            )
        x = join(sets[k][0] for k in samples)
        tagged = x["score"] >= wp
        cats = {
            "inclusive": tagged | True,
            "fail": ~tagged,
            "pass_bb": tagged & (x["xbb"] > x["xcc"]),
            "pass_cc": tagged & (x["xcc"] > x["xbb"]),
        }
        cats |= {c: in_txbb(x, c) for c in CATEGORIES}
        # the last range is the full analysis selection above 450 GeV
        for lo, hi in ((350.0, 450.0), (450.0, np.inf)):
            for cat, sel in cats.items():
                den = (
                    sel & (x["cand_pt"] > lo) & (x["cand_pt"] <= hi) & (x["cand_msd"] > cfg.MSD[0])
                )
                eff, unc, n = efficiency(x, den, x["pass"])
                rows.append(
                    {"year": year, "signal": signal, "pt_lo": lo, "pt_hi": hi, "category": cat}
                    | {"eff": eff, "stat": unc, "neff": n}
                )
                print(
                    f"{year:9}{signal:4}{lo:.0f}-{hi:<5.0f}{cat:12}{100 * eff:7.2f} +- {100 * unc:.2f} %"
                )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / f"signal_efficiency_{year}.csv", rows)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--records", required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--years", nargs="+", default=cfg.YEARS, choices=cfg.YEARS)
    ap.add_argument(
        "--signal", action="store_true", help="signal efficiency instead of the scale factors"
    )
    ap.add_argument(
        "--triggers",
        choices=["measured", "analysis"],
        default="measured",
        help="OR of config.py (default) or of src/hbb/triggers.json",
    )
    ap.add_argument("--eta-template", help="npz with jet eta (lo, hi) for records without cand_eta")
    args = ap.parse_args()
    for year in args.years:
        measured, applied = cfg.JET_TRIGGERS[year], cfg.analysis_triggers(year)
        if set(measured) != set(applied):
            print(f"WARNING {year}: the OR of config.py and src/hbb/triggers.json differ")
            print("  only config.py:    ", sorted(set(measured) - set(applied)))
            print("  only triggers.json:", sorted(set(applied) - set(measured)))
        triggers = measured if args.triggers == "measured" else applied
        if args.signal:
            signal_efficiency(args.records, year, args.out_dir, triggers)
        else:
            measure(args.records, year, args.out_dir, triggers, args.eta_template)


if __name__ == "__main__":
    main()
