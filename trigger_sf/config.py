"""Definitions of the jet-trigger scale-factor measurement: triggers, samples, categories and bins."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))

from hbb.jerc_eras import jec_eras, jer_eras
from hbb.taggers import b_taggers

YEARS = ["2022", "2022EE", "2023", "2023BPix", "2024"]

# ---------------------------------------------------------------- triggers
# Jet-trigger OR the scale factors are measured for. measure_sf.py compares it with
# src/hbb/triggers.json (applied in the skims) and reports any difference.
_OR_2022 = [
    "AK8PFJet250_SoftDropMass40_PFAK8ParticleNetBB0p35",
    "QuadPFJet70_50_40_35_PFBTagParticleNet_2BTagSum0p65",
    "PFJet500",
    "AK8PFJet425_SoftDropMass40",
    "PFHT1050",
]
_OR_2023 = [
    "AK8PFJet250_SoftDropMass40_PNetBB0p06",
    "PFHT340_QuadPFJet70_50_40_40_PNet2BTagMean0p70",
    "PFJet500",
    "AK8PFJet425_SoftDropMass40",
    "PFHT1050",
]
JET_TRIGGERS = {
    "2022": _OR_2022,
    "2022EE": _OR_2022,
    "2023": _OR_2023,
    "2023BPix": _OR_2023,
    "2024": [
        "AK8PFJet250_SoftDropMass40_PNetBB0p06",
        "PFHT340_QuadPFJet70_50_40_40_PNet2BTagMean0p70",
        "PFJet500",
        "AK8PFJet380_SoftDropMass30",
        "PFHT1050",
    ],
}
# Stored in the records in addition, so that the OR can be changed without rerunning
EXTRA_TRIGGERS = {"2024": ["AK8PFJet425_SoftDropMass30"]}
# Reference OR. IsoMu24 is not used in the QCD region, where the muon is not isolated.
MUON_TRIGGERS = ["Mu50", "CascadeMu100", "HighPtTkMu100", "IsoMu24"]


def analysis_triggers(year):
    """The OR applied by the categorizer."""
    return json.loads((REPO / "src/hbb/triggers.json").read_text())[year]


# ---------------------------------------------------------------- samples
NANO_INDEX = dict.fromkeys(YEARS, "data/nanoindex_v14_private.json")
NANO_INDEX["2024"] = "data/nanoindex_v15.json"

# 2023C v1 and v2 do not contain the PNetBB0p06 path
MUON_DATA = {
    "2022": ["Muon_Run2022C", "Muon_Run2022D"],
    "2022EE": ["Muon_Run2022E", "Muon_Run2022F", "Muon_Run2022G"],
    "2023": ["Muon_Run2023Cv3", "Muon_Run2023Cv4"],
    "2023BPix": ["Muon_Run2023D"],
    "2024": [f"Muon_Run2024{e}" for e in "CDEFGHI"],
}
TTBAR = "TTtoLNu2Q"

# QCD_PT-*_MuEnrichedPt5 cross sections [pb], the same in all campaigns (XSDB, as in
# https://github.com/LPC-HH/HH4b/blob/main/src/HH4b/xsecs.py). Files: qcd_mu_files.json.
QCD_XSEC = {
    "PT_120to170": 22980.0,
    "PT_170to300": 7763.0,
    "PT_300to470": 699.1,
    "PT_470to600": 68.24,
    "PT_600to800": 21.37,
    "PT_800to1000": 3.913,
    "PT_1000": 1.323,
}
# Not used above 450 GeV: a few events with very large weights
QCD_DROP_HIGH_PT = ["PT_170to300"]

# Signal samples for the trigger efficiency. VH: hadronic V decays, combined with these cross
# sections [pb].
VH_XSEC = {
    "WminusH_Hto2B_Wto2Q_M-125": 0.349,
    "WplusH_Hto2B_Wto2Q_M-125": 0.222,
    "ZH_Hto2B_Zto2Q_M-125": 0.3253,
    "ggZH_Hto2B_Zto2Q_M-125": 0.05477,
}


def signal_samples(year):
    old = year != "2024"
    return {
        "ggF": ["GluGluHto2B_PT-200_M-125" if old else "GluGluHto2B_M-125"],
        "VBF": ["VBFHto2B_M-125_dipoleRecoilOn" if old else "VBFHto2B_M-125"],
        "VH": list(VH_XSEC),
    }


# Files with a corrupt basket (matched on the file name)
BAD_FILES = {
    "a7d8632e-0a31-4d72-9d55-65df40527939.root",  # 2024 QCD_MuEnriched PT_800to1000, FatJet_neHEF
}

# ---------------------------------------------------------------- objects
GOLDEN_JSON = {
    "2022": "Cert_Collisions2022_355100_362760_Golden.json",
    "2022EE": "Cert_Collisions2022_355100_362760_Golden.json",
    "2023": "Cert_Collisions2023_366442_370790_Golden.json",
    "2023BPix": "Cert_Collisions2023_366442_370790_Golden.json",
    "2024": "Cert_Collisions2024_378981_386951_Golden.json",
}
# JME corrections, the files used in src/hbb/corrections.py. submit.py ships copies in corrections/.
_JME = "/cvmfs/cms-griddata.cern.ch/cat/metadata/JME"
_JME_DIR = {
    "2022": "Run3-22CDSep23-Summer22-NanoAODv12",
    "2022EE": "Run3-22EFGSep23-Summer22EE-NanoAODv12",
    "2023": "Run3-23CSep23-Summer23-NanoAODv12",
    "2023BPix": "Run3-23DSep23-Summer23BPix-NanoAODv12",
    "2024": "Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15",
}


def jme_json(name, year):
    """name: jetid or fatJet_jerc"""
    local = HERE / "corrections" / year / f"{name}.json.gz"
    return local if local.exists() else Path(f"{_JME}/{_JME_DIR[year]}/latest/{name}.json.gz")


JEC_TAG, JER_TAG = jec_eras, jer_eras
# Years where the AK8 JEC (and the JER in simulation) are re-applied. The jet pT stored in the
# private NanoAODv14 of 2022-2023 agrees with the analysis JEC within 0.4%.
APPLY_JEC = ["2024"]

# Medium AK4 b-tag of the ttbar region: (branch, cut)
BTAG = {y: next((t, wp["M"]) for t, wp in b_taggers[y]["AK4"].items()) for y in YEARS}

# ---------------------------------------------------------------- categories and bins
TXBBCC_WP = 0.82  # fail / pass-bb / pass-cc, used for the signal efficiency
TXBB_BINS = {"txbb_lt04": (0.0, 0.4), "txbb_04to06": (0.4, 0.6), "txbb_ge06": (0.6, 1.0)}
PT_BINS = [(350.0, 450.0), (450.0, 1200.0)]
RECORD_PT_MIN = 300.0  # candidate-jet pT floor of the records
MUON_PT_MIN = 55.0
MSD = (40.0, 300.0)


def record_corrections(year):
    """JME files needed to make the records"""
    return ["jetid"] + (["fatJet_jerc"] if year in APPLY_JEC else [])
