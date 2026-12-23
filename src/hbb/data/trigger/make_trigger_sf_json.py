"""Jet-trigger scale factors (2022, 2022EE, 2023, 2023BPix, 2024) as a correctionlib file, in candidate-jet pT x TXbb bins.

Inputs (trigger-SF study output, --sf-dir):
  - 450-1200: an_trig_sf_txbb.csv (final AN values, tab:trig_sf)
  - 350-450:  figures_lowbin_v14mc/<Y>/integrated.csv : QCD mu-enriched (non-isolated muon) SF, alpha (nominal)
              figures_lowbin_tight/tight_<Y>_v3.csv   : tight-ttbar SF (sample-dependence systematic)
              2024: figures_jec/sf_2024_{qcd_mu,tight}_jec.csv instead, same quantities measured with the
              analysis AK8 jet energy corrections (Summer24Prompt24_V5) applied to the NanoAODv15 jets
  - jet energy scale: figures_jec/jes_sources_<Y>_{lo,hi}.csv, relative SF change when the simulated jet pT is shifted by each
              regrouped JES source; keys "JESRegrouped<source>[<4-digit year>]{Up,Down}" (skim-folder names) and "JES{Up,Down}" (total).
              Not part of up/down: apply them together with the same JES variation of the jet pT.
Uncertainty = stat (+) |SF_QCDmu - SF_ttbar| (+) |1 - alpha|, as in the AN tables (tab:trig_sf, tab:trig_sf_lowpt).
TXbb = Xbb / (Xbb + QCD) of the candidate jet (skim column FatJet0_ParTPXbbVsQCD).

Usage: python make_trigger_sf_json.py --sf-dir <trigger-SF study dir> [--years 2022 2022EE 2023 2023BPix 2024] [--out jet_trigger_sf_txbb.json]
"""
import argparse
import csv
import json
import math

SF_DIR = "."  # trigger-SF study output directory, set with --sf-dir
PT_EDGES = [350.0, 450.0, 1200.0]
TXBB_EDGES = [0.0, 0.4, 0.6, 1.0]
TXBB_CATS = ["txbb_lt04", "txbb_04to06", "txbb_ge06"]


def load(year):
    if year == "2024":
        q, t = ({(r["cat"], r["lo"], r["hi"]): r for r in csv.DictReader(open(f"{SF_DIR}/figures_jec/sf_2024_{m}_jec.csv"))
                 if r["method"] in ("qcd_mu", "tight_tt")} for m in ("qcd_mu", "tight"))
        return q, t
    qcd = {(r["cat"], r["pt_lo"], r["pt_hi"]): r
           for r in csv.DictReader(open(f"{SF_DIR}/figures_lowbin_v14mc/{year}/integrated.csv"))
           if r["method"] == "qcd_mu"}
    tt = {(r["cat"], r["lo"], r["hi"]): r
          for r in csv.DictReader(open(f"{SF_DIR}/figures_lowbin_tight/tight_{year}_v3.csv"))
          if r["selection"] == "tight" and r["scheme"] == "txbb"}
    return qcd, tt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", default=["2022", "2022EE", "2023", "2023BPix", "2024"])
    ap.add_argument("--out", default="jet_trigger_sf_txbb.json")
    ap.add_argument("--sf-dir", default=SF_DIR, help="directory with an_trig_sf_txbb.csv, figures_lowbin_v14mc/, figures_lowbin_tight/")
    a = ap.parse_args()
    globals()["SF_DIR"] = a.sf_dir
    corrs = [build(y) for y in a.years]
    cset = {"schema_version": 2, "description": "hbb jet-trigger SFs, candidate AK8 jet pT x TXbb", "corrections": corrs}
    json.dump(cset, open(a.out, "w"), indent=1)
    print("wrote", a.out, "with", [c["name"] for c in corrs])


def build(year):
    qcd, tt = load(year)

    # 450-1200: final AN values (2D-map pipeline, an_trig_sf_txbb.csv); 350-450: low-pT study (above)
    an = {r["category"]: r for r in csv.DictReader(open(f"{SF_DIR}/an_trig_sf_txbb.csv")) if r["year"] == year}

    rows, nom, up, down = [], [], [], []
    for lo, hi in zip(PT_EDGES[:-1], PT_EDGES[1:]):
        for cat in TXBB_CATS:
            if lo >= 450.0:
                r = an[cat]
                sf, stat, sample, corr, tot = (float(r[k]) for k in ("sf", "stat", "sample", "corr", "total"))
            else:
                key = (cat, f"{lo:.0f}", f"{hi:.0f}")
                q, t = qcd[key], tt[key]
                sf, stat = float(q["sf"]), float(q["sf_err"])
                sample = abs(sf - float(t["sf"]))
                corr = abs(1.0 - float(q["alpha"]))
                tot = math.sqrt(stat ** 2 + sample ** 2 + corr ** 2)
            rows.append((lo, hi, cat, sf, stat, sample, corr, tot))
            nom.append(sf)
            up.append(sf + tot)
            down.append(sf - tot)

    # flat content, last input varies fastest -> pt outer, txbb inner
    variations = [("nominal", nom), ("up", up), ("down", down)]
    jes = [{r["cat"]: r for r in csv.DictReader(open(f"{SF_DIR}/figures_jec/jes_sources_{year}_{part}.csv"))} for part in ("lo", "hi")]
    for k in jes[0][TXBB_CATS[0]]:
        if k.startswith("JES"):
            variations.append((k, [n * (1.0 + float(jes[i // 3][c][k])) for i, (n, c) in enumerate(zip(nom, 2 * TXBB_CATS))]))

    corr_obj = {
        "name": f"jet_trigger_sf_{year}",
        "description": "Jet-trigger SF (QCD mu-enriched method), candidate AK8 jet pT x TXbb = Xbb/(Xbb+QCD); "
                       "up/down = stat (+) |QCDmu - tight ttbar| (+) |1-alpha|; JES effect in separate keys",
        "version": 1,
        "inputs": [
            {"name": "systematic", "type": "string", "description": "nominal, up, down; JES<source>Up/Down with the matching JES variation of the jet pT"},
            {"name": "pt", "type": "real", "description": "candidate AK8 jet pT [GeV]"},
            {"name": "txbb", "type": "real", "description": "Xbb / (Xbb + QCD) of the candidate jet"},
        ],
        "output": {"name": "weight", "type": "real"},
        "data": {
            "nodetype": "category",
            "input": "systematic",
            "content": [
                {"key": k, "value": {"nodetype": "multibinning", "inputs": ["pt", "txbb"],
                                     "edges": [PT_EDGES, TXBB_EDGES], "content": v, "flow": "clamp"}}
                for k, v in variations
            ],
        },
    }
    print(f"== {year}")
    print(f"{'pT':>10} {'TXbb':>12} {'SF':>7} {'stat':>7} {'sample':>7} {'|1-a|':>7} {'total':>7}")
    for lo, hi, cat, sf, stat, sample, corr, tot in rows:
        print(f"{lo:.0f}-{hi:.0f} {cat:>12} {sf:7.4f} {stat:7.4f} {sample:7.4f} {corr:7.4f} {tot:7.4f}")
    return corr_obj


if __name__ == "__main__":
    main()
