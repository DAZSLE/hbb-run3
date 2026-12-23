"""Select events for the trigger scale factors and store one compact record per event.

Regions
  qcdmu   QCD-enriched, nominal: >= 1 non-isolated loose muon, no isolated loose muon;
          data / QCD mu-enriched simulation
  ttbar   alternative: >= 1 isolated loose muon; the lepton veto and the b-tagged AK4 jet of the
          tight ttbar selection are stored as flags; data / TTtoLNu2Q
  signal  no muon requirement; signal simulation

The muon has dR > 0.8 from the leading AK8 jet. The candidate jet is the one with the highest
TXbbcc of the two leading AK8 jets. Trigger decisions are stored as bit masks and not required.

One job of the list written by submit.py:
  python make_records.py --jobs jobs.json --job qcdmu_2024_data_000 --out-dir records
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import awkward as ak
import config as cfg
import correctionlib
import numpy as np
import uproot
from coffea import processor, util
from coffea.lumi_tools import LumiMask
from coffea.nanoevents import NanoAODSchema

REDIRECTORS = ("cmsxrootd.fnal.gov", "cms-xrd-global.cern.ch", "xrootd-cms.infn.it")


@lru_cache(maxsize=8)
def corrections(name, year):
    return correctionlib.CorrectionSet.from_file(str(cfg.jme_json(name, year)))


def flat(x):
    return np.nan_to_num(ak.to_numpy(ak.fill_none(ak.flatten(x), 0)).astype(np.float64))


def number(x, default=-1.0):
    return ak.to_numpy(ak.fill_none(x, default))


# ---------------------------------------------------------------- jets
def scores(jets):
    """(TXbbcc, Xbb, Xcc) of GloParT"""
    xbb, xcc = ak.fill_none(jets.globalParT3_Xbb, 0.0), ak.fill_none(jets.globalParT3_Xcc, 0.0)
    qcd = ak.fill_none(jets.globalParT3_QCD, 0.0)
    return (xbb + xcc) / (xbb + xcc + qcd + 1e-12), xbb, xcc


def tight_id(jets, algo, year):
    """Tight PUPPI jet ID from the POG file (the inputs have no jetId branch)."""
    ch = np.clip(flat(jets.chMultiplicity), 0, 100).astype(np.int64)
    ne = np.clip(flat(jets.neMultiplicity), 0, 100).astype(np.int64)
    fractions = [
        np.clip(flat(jets[f]), 0, 1) for f in ("chHEF", "neHEF", "chEmEF", "neEmEF", "muEF")
    ]
    n = ak.num(jets)
    if len(ch) == 0:
        return ak.unflatten(np.zeros(0, dtype=bool), n)
    corr = corrections("jetid", year)[f"{algo}PUPPI_Tight"]
    out = corr.evaluate(np.clip(flat(jets.eta), -4.7, 4.7), *fractions, ch, ne, ch + ne)
    return ak.unflatten(np.asarray(out).astype(bool), n)


def corrected_pt(events, year, is_mc):
    """AK8 pT = raw pT x L1L2L3Res; in simulation also the hybrid JER smearing."""
    fj, n = events.FatJet, ak.to_numpy(ak.num(events.FatJet))
    cset = corrections("fatJet_jerc", year)
    raw = flat(fj.pt) * (1.0 - flat(fj.rawFactor))
    x = {
        "JetA": flat(fj.area),
        "JetEta": flat(fj.eta),
        "JetPhi": flat(fj.phi),
        "JetPt": raw,
        "Rho": np.repeat(ak.to_numpy(events.Rho.fixedGridRhoFastjetAll).astype(np.float64), n),
        "run": np.repeat(ak.to_numpy(events.run).astype(np.float64), n),
    }
    level = f"{cfg.JEC_TAG[year]}_{'MC' if is_mc else 'DATA'}_L1L2L3Res_AK8PFPuppi"
    jec = cset.compound[level]
    pt = raw * jec.evaluate(*[x[i.name] for i in jec.inputs])
    if is_mc and len(pt):
        x["JetPt"] = pt
        res, sf = (
            c.evaluate(*[x[i.name] for i in c.inputs])
            for c in (
                cset[f"{cfg.JER_TAG[year]}_MC_{k}_AK8PFPuppi"]
                for k in ("PtResolution", "ScaleFactor")
            )
        )
        gen = flat(fj.matched_gen.pt)
        rng = np.random.default_rng(
            [int(events.event[0]), int(events.luminosityBlock[0]), len(events)]
        )
        smear = 1.0 + np.sqrt(np.maximum(sf**2 - 1.0, 0.0)) * res * rng.standard_normal(len(pt))
        pt = pt * np.maximum(np.where(gen > 0, 1.0 + (sf - 1.0) * (pt - gen) / pt, smear), 1e-3)
    return ak.unflatten(pt.astype(np.float32), n)


def trigger_bits(events, names):
    out = np.zeros(len(events), dtype=np.int64)
    for i, name in enumerate(names):
        if name in events.HLT.fields:
            out |= ak.to_numpy(events.HLT[name]).astype(np.int64) << i
    return out


# ---------------------------------------------------------------- selection
class Records(processor.ProcessorABC):
    def __init__(self, year, region):
        self.year, self.region = year, region
        self.legs = cfg.JET_TRIGGERS[year] + cfg.EXTRA_TRIGGERS.get(year, [])

    def process(self, events):
        year, region = self.year, self.region
        is_mc = "genWeight" in events.fields
        meta = {"n_input": len(events), "sumw": float(ak.sum(events.genWeight)) if is_mc else 0.0}
        if not is_mc:
            mask = LumiMask(str(cfg.REPO / "src/hbb/data" / cfg.GOLDEN_JSON[year]))
            events = events[
                np.asarray(mask(np.asarray(events.run), np.asarray(events.luminosityBlock)))
            ]
        columns = self.select(events, year, region, is_mc) if len(events) else {}
        return {events.metadata["dataset"]: {"columns": columns, **meta}}

    def select(self, events, year, region, is_mc):
        if year in cfg.APPLY_JEC:
            events["FatJet"] = ak.with_field(events.FatJet, corrected_pt(events, year, is_mc), "pt")
        fj, mu = events.FatJet, events.Muon

        # baseline
        fj_score = scores(fj)[0]
        sel = ak.any(events.Jet.pt > 15, axis=1)
        sel = sel & ak.any((fj.pt > 250) & (abs(fj.eta) < 2.5) & (fj_score > 0.4), axis=1)
        good = fj[(fj.pt > 200) & (abs(fj.eta) < 2.5) & tight_id(fj, "AK8", year)][:, :2]
        cand = ak.firsts(good[ak.argmax(scores(good)[0], axis=1, keepdims=True)])
        score, xbb, xcc = scores(cand)
        sel = sel & ak.fill_none(
            (cand.pt > cfg.RECORD_PT_MIN) & (cand.msoftdrop > cfg.MSD[0]), False
        )

        lead = ak.firsts(fj)
        out = {
            "lead_pt": number(lead.pt),
            "lead_msd": number(lead.msoftdrop),
            "cand_pt": number(cand.pt),
            "cand_eta": number(cand.eta, 0.0),
            "cand_msd": number(cand.msoftdrop),
            "score": number(score),
            "xbb": number(xbb),
            "xcc": number(xcc),
            "sig_bits": trigger_bits(events, self.legs),
            "weight": ak.to_numpy(events.genWeight) if is_mc else np.ones(len(events)),
            "run": ak.to_numpy(events.run),
        }
        if region != "signal":
            loose = (abs(mu.eta) < 2.4) & mu.looseId
            iso = mu.pfRelIso04_all < 0.25
            # reference muon, away from the leading AK8 jet
            ref = mu[(mu.pt > 25) & loose & (iso if region == "ttbar" else ~iso)]
            dphi = np.abs((ref.phi - ak.fill_none(lead.phi, 0.0) + np.pi) % (2 * np.pi) - np.pi)
            ref = ref[np.hypot(dphi, ref.eta - ak.fill_none(lead.eta, 999.0)) > 0.8]
            out["mu_pt"] = number(ak.max(ref.pt, axis=1))
            sel = sel & (out["mu_pt"] > 25)
            bits = trigger_bits(events, cfg.MUON_TRIGGERS)
            if region == "qcdmu":
                sel = sel & ~ak.any((mu.pt > 25) & loose & iso, axis=1)
                bits &= ~(1 << cfg.MUON_TRIGGERS.index("IsoMu24"))
            else:
                out.update(self.ttbar_flags(events, year, cand, mu, loose & iso))
            out["ref_bits"] = bits
        sel = ak.to_numpy(sel)
        # lists: coffea joins the chunks of a file with +
        return {k: [np.asarray(v)[sel]] for k, v in out.items()}

    @staticmethod
    def ttbar_flags(events, year, cand, mu, iso_loose):
        """tt_lepveto: no second isolated muon, no electron. tt_btag: a medium b-tagged AK4 jet
        away from the candidate jet and the muon."""
        ele, jets = events.Electron, events.Jet
        n_mu = ak.sum((mu.pt > 30) & iso_loose, axis=1)
        n_ele = ak.sum((ele.pt > 30) & (abs(ele.eta) < 2.5) & (ele.cutBased >= 2), axis=1)
        ref = ak.firsts(mu[(mu.pt > cfg.MUON_PT_MIN) & iso_loose])
        jets = jets[(jets.pt > 30) & (abs(jets.eta) < 2.5) & tight_id(jets, "AK4", year)]
        branch, cut = cfg.BTAG[year]
        tagged = ak.fill_none(jets[branch], -1.0) >= cut
        away = (ak.fill_none(jets.delta_r(cand), 0.0) > 0.8) & (
            ak.fill_none(jets.delta_r(ref), 9.0) > 0.4
        )
        return {
            "tt_lepveto": ak.to_numpy((n_mu <= 1) & (n_ele == 0)),
            "tt_btag": number(ak.any(tagged & away, axis=1), False),
        }

    def postprocess(self, accumulator):
        return accumulator


# ---------------------------------------------------------------- running
def redirect(url, attempt):
    """The same file through another redirector on a retry (files on EOS stay where they are)."""
    host, path = url[len("root://") :].split("/", 1)
    if attempt == 0 or host not in REDIRECTORS:
        return url
    return f"root://{REDIRECTORS[(REDIRECTORS.index(host) + attempt) % len(REDIRECTORS)]}/{path}"


def run_file(runner, dataset, url, proc, tries=4, wait=60):
    """Process one file. Retried until every event is processed: the runner can skip a file or a
    chunk without an error. Raises if that never happens, so that no incomplete output is saved."""
    for i in range(tries):
        try:
            with uproot.open(redirect(url, i), timeout=300) as f:
                expected = f["Events"].num_entries
            if expected == 0:
                return None
            out, metrics = runner(
                {dataset: [redirect(url, i)]}, treename="Events", processor_instance=proc
            )
            if metrics["entries"] == expected:
                return out[dataset]
            print(f"{url}: {metrics['entries']} of {expected} events", flush=True)
        except Exception as e:
            print(f"{url}: {e!r}", flush=True)
        if i < tries - 1:
            time.sleep(wait)
    raise RuntimeError(f"{url} was not processed completely after {tries} tries")


def merge(parts):
    """Outputs of the chunks or files of one dataset"""
    filled = [p["columns"] for p in parts if p["columns"]]
    columns = (
        {k: np.concatenate([a for c in filled for a in c[k]]) for k in filled[0]} if filled else {}
    )
    return {
        "columns": columns,
        "n_input": sum(p["n_input"] for p in parts),
        "sumw": sum(p["sumw"] for p in parts),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--jobs", default="jobs.json", help="job list written by submit.py")
    ap.add_argument("--job", required=True, help="name of the job")
    ap.add_argument("--out-dir", default="records")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-files", type=int, help="for tests")
    args = ap.parse_args()

    job = json.loads(Path(args.jobs).read_text())[args.job]
    for name in cfg.record_corrections(job["year"]):
        corrections(name, job["year"])  # a missing file stops the job here
    proc = Records(job["year"], job["region"])
    runner = processor.Runner(
        executor=processor.FuturesExecutor(compression=None, workers=args.workers),
        schema=NanoAODSchema,
        savemetrics=True,
        chunksize=100_000,
        xrootdtimeout=300,
    )
    out = {}
    for dataset, files in job["files"].items():
        parts = [run_file(runner, dataset, f, proc) for f in files[: args.max_files]]
        out[dataset] = merge([p for p in parts if p is not None])
        print(
            f"{dataset}: {out[dataset]['n_input']} events, {len(out[dataset]['columns'].get('weight', []))} selected"
        )
    out["__meta__"] = {k: job[k] for k in ("year", "region", "kind")} | {
        "legs": proc.legs,
        "jec": cfg.JEC_TAG[job["year"]] if job["year"] in cfg.APPLY_JEC else None,
    }
    path = Path(args.out_dir) / job["region"] / job["year"] / f"{args.job}.coffea"
    path.parent.mkdir(parents=True, exist_ok=True)
    util.save(out, str(path))
    print("saved", path)


if __name__ == "__main__":
    sys.exit(main())
