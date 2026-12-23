# Jet-trigger scale factors and signal trigger efficiency

Measures the data/simulation scale factors (SF) of the jet-trigger OR in bins of candidate-jet pT
(350–450, 450–1200 GeV) and TXbb = Xbb / (Xbb + QCD) (< 0.4, 0.4–0.6, ≥ 0.6), for 2022, 2022EE, 2023,
2023BPix and 2024, and the trigger efficiency in signal simulation.

## Method

Events are selected with a single-muon trigger and an offline muon with pT > 55 GeV, away from the leading
AK8 jet. SF = efficiency of the jet-trigger OR in data / in simulation.

| | region | simulation | use |
|---|---|---|---|
| `qcdmu` | non-isolated muon, no isolated muon | QCD mu-enriched | nominal |
| `ttbar` | isolated muon, no other lepton, b-tagged AK4 jet | TTtoLNu2Q | alternative |
| `signal` | no muon | ggF, VBF, VH | signal efficiency |

Uncertainty: statistical ⊕ \|SF(QCD mu) − SF(ttbar)\| ⊕ \|1 − alpha\|, where alpha is the correlation of the
jet and muon triggers in simulation. The effect of the jet energy scale is given per source and is not
part of the total: it is to be varied together with the same source in the analysis.

2024 uses the AK8 JEC and JER of the analysis (`src/hbb/jerc_eras.py`). 2022–2023 use the pT stored in the
private NanoAODv14, which agrees with the analysis JEC within 0.4%.

## Files

- `config.py`: triggers, samples, cross sections, categories and bins
- `make_records.py`: event selection; one record per selected event
- `submit.py`: job list, condor submission, check for missing jobs
- `measure_sf.py`: SF, uncertainties, per-trigger and per-era tables, efficiency plots, signal efficiency
- `export_json.py`: correctionlib file for the analysis
- `qcd_mu_files.json`: QCD mu-enriched files, which are not in `data/nanoindex_*.json`

## Running

On cmslpc, in this directory, with a valid grid proxy. `submit.py` runs outside of the container:

```bash
python3 submit.py --tag 26Dec23            # writes jobs/26Dec23/, nothing is submitted
python3 submit.py --tag 26Dec23b --submit  # writes and submits (all years: about 550 jobs)
python3 submit.py --tag 26Dec23b --check   # lists the jobs without output; add --submit to resubmit them
```

A job fails, and writes no output, if any of its files was not read completely. The measurement stops if a
job of the list is missing.

The other scripts run in the container used for the jobs:

```bash
IMAGE=/cvmfs/unpacked.cern.ch/registry.hub.docker.com/coffeateam/coffea-dask-almalinux8:2025.10.2-py3.10
apptainer shell -B /uscms_data -B /cvmfs/cms.cern.ch -B /cvmfs/cms-griddata.cern.ch $IMAGE

python3 measure_sf.py --records jobs/26Dec23b/records --out-dir results            # < 1 minute per year
python3 measure_sf.py --records jobs/26Dec23b/records --out-dir results --signal
python3 export_json.py --results results --out ../src/hbb/data/trigger/jet_trigger_sf_txbb.json
```

## Trigger lists

The SFs are valid only for the trigger OR they were measured with (`JET_TRIGGERS` in `config.py`).
`measure_sf.py` prints a warning if it differs from `src/hbb/triggers.json`, which is applied in the skims.
At the moment they differ for 2024:

- measured, and documented in the AN: `AK8PFJet380_SoftDropMass30` and `PFHT340_QuadPFJet70_50_40_40_PNet2BTagMean0p70`
- `triggers.json`: `AK8PFJet425_SoftDropMass30`, no `PFHT340_QuadPFJet` path

The records contain the decisions of both, so `--triggers analysis` measures the SFs for the OR of
`triggers.json` without new jobs.
