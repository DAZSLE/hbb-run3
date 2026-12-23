"""Write the scale factors of measure_sf.py as a correctionlib file for the analysis.

  python export_json.py --results results --out ../src/hbb/data/trigger/jet_trigger_sf_txbb.json

One correction per year, jet_trigger_sf_<year>, with inputs (systematic, pt, txbb) of the candidate jet.
systematic: nominal, up, down (stat, sample and corr in quadrature) and JES<source>Up/Down, to be used
together with the same JES variation of the jet pT.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import config as cfg


def build(year, path):
    with path.open() as f:
        table = {(float(r["pt_lo"]), r["category"]): r for r in csv.DictReader(f)}
    # the last input varies fastest: pt outer, txbb inner
    rows = [table[lo, cat] for lo, _ in cfg.PT_BINS for cat in cfg.TXBB_BINS]
    sf, total = ([float(r[k]) for r in rows] for k in ("sf", "total"))
    values = {
        "nominal": sf,
        "up": [s + t for s, t in zip(sf, total)],
        "down": [s - t for s, t in zip(sf, total)],
    }
    for name in rows[0]:
        if name.startswith("JES"):
            values[name] = [s * (1 + float(r[name])) for s, r in zip(sf, rows)]
    pt_edges = [b[0] for b in cfg.PT_BINS] + [cfg.PT_BINS[-1][1]]
    txbb_edges = [b[0] for b in cfg.TXBB_BINS.values()] + [1.0]
    return {
        "name": f"jet_trigger_sf_{year}",
        "description": "Jet-trigger SF (QCD mu-enriched method), candidate AK8 jet pT x TXbb = Xbb/(Xbb+QCD); "
        "up/down = stat (+) |QCDmu - tight ttbar| (+) |1-alpha|; JES effect in separate keys",
        "version": 1,
        "inputs": [
            {
                "name": "systematic",
                "type": "string",
                "description": "nominal, up, down; JES<source>Up/Down with the matching JES variation of the jet pT",
            },
            {"name": "pt", "type": "real", "description": "candidate AK8 jet pT [GeV]"},
            {
                "name": "txbb",
                "type": "real",
                "description": "Xbb / (Xbb + QCD) of the candidate jet",
            },
        ],
        "output": {"name": "weight", "type": "real"},
        "data": {
            "nodetype": "category",
            "input": "systematic",
            "content": [
                {
                    "key": key,
                    "value": {
                        "nodetype": "multibinning",
                        "inputs": ["pt", "txbb"],
                        "edges": [pt_edges, txbb_edges],
                        "content": content,
                        "flow": "clamp",
                    },
                }
                for key, content in values.items()
            ],
        },
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("jet_trigger_sf_txbb.json"))
    ap.add_argument("--years", nargs="+", default=cfg.YEARS, choices=cfg.YEARS)
    args = ap.parse_args()
    out = {
        "schema_version": 2,
        "description": "hbb jet-trigger SFs, candidate AK8 jet pT x TXbb",
        "corrections": [build(y, args.results / f"sf_{y}.csv") for y in args.years],
    }
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
