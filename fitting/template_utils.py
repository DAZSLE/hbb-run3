"""
Template Creation Utilities - common helper functions for creating templates
and dealing with systematics

Lara Zygala March 2026
"""

import functools
import json
import re
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import uproot
import pickle
import hist
import gc
import shelve
from pathlib import Path
import subprocess
import time


# --- REGION DIRECTORY MAPPING ---
# Maps the keys in setup.json to the actual directory names on EOS
REGION_MAP = {
    "zgcr": "control-zgamma",
    "mucr": "control-tt",
    "zmmcr": "control-zmumu",
    "vh": "signal-vh",
    "vbf": "signal-vbf",
    "ggf": "signal-ggf",
}

def cat_value(setup, region_key, key, default=None):
    """Category-level setting, falling back to the top-level setup value."""
    reg_cfg = setup["categories"].get(region_key, {})
    return reg_cfg.get(key, setup.get(key, default))


def cat_pt_range(setup, region_key):
    """(pt_min, pt_max) of a category: "pt_min"/"pt_max" keys, else pt_min_scale / 1200."""
    return (
        float(cat_value(setup, region_key, "pt_min", setup.get("pt_min_scale", 450.0))),
        float(cat_value(setup, region_key, "pt_max", 1200.0)),
    )


def cat_region(setup, region_key):
    """Skim region a category reads: "region" key (e.g. ggf350 -> signal-ggf), else REGION_MAP."""
    return setup["categories"][region_key].get("region", REGION_MAP.get(region_key))


#systematics special groupings
folder_systs = ["JES", "JER", "UES", "MuonPTScale", "MuonPTRes"]

# Regrouped JES sources: one skim folder per source since the 26Dec08 skims (before: a single "JES").
# "JESRegrouped" in active_systematics stands for all of them.
jes_regrouped_correlated = ["FlavorQCD", "RelativeBal", "Absolute", "BBEC1", "EC2", "HF"]
jes_regrouped_uncorrelated = ["RelativeSample", "Absolute", "BBEC1", "EC2", "HF"]


def incomplete_folders(data_dir, folders):
    """[(dataset, variation, n_jobs, n_missing)] for (dataset, variation) skim folders that lack parquet files
    of jobs that have a pickle: their yields would be low by about n_missing / n_jobs."""
    def parts(d, pattern):
        return {int(m.group(1)) for f in Path(d).glob("*") for m in [re.search(pattern, f.name)] if m}

    def check(folder):
        dataset, variation = folder
        base = Path(data_dir) / dataset
        jobs = parts(base / "pickles", r"^out_(\d+)\.pkl$")
        found = set()
        for region in (base / "parquet" / variation).glob("*"):
            found |= parts(region, r"^part(\d+)\.parquet$")
        return dataset, variation, len(jobs), len(jobs - found)

    def check_retry(folder, attempts=4):
        # the EOS mount occasionally reports an existing folder as missing
        for i in range(attempts):
            try:
                return check(folder)
            except OSError:
                if i == attempts - 1:
                    raise
                time.sleep(2 * (i + 1))

    with ThreadPoolExecutor(8) as ex:
        return [r for r in ex.map(check_retry, sorted(set(folders))) if r[3]]


def jes_regrouped_sources(year):
    """Skim-folder names (without Up/Down); the year-dependent sources end in the 4-digit year."""
    y = str(year)[:4]
    return [f"JESRegrouped{s}" for s in jes_regrouped_correlated] + [f"JESRegrouped{s}{y}" for s in jes_regrouped_uncorrelated]


def expand_systematics(active, year):
    """active_systematics of a setup, with "JESRegrouped" replaced by its individual sources."""
    out = []
    for s in active:
        out.extend(jes_regrouped_sources(year) if s == "JESRegrouped" else [s])
    return out


def is_folder_syst(name):
    """Systematics read from their own skim folder (event-level shifts) rather than from a weight column."""
    return name in folder_systs or name.startswith("JESRegrouped")

analysis_systs = ["pdf_Higgs", "scalevar7pt", "scalevar3pt"]
year_systs = ["btagSFb", "btagSFc", "btagSFlight"]
sig_th_systs = ["pdf_Higgs", "ISRPartonShower", "FSRPartonShower", "QCDScale"]

#Add "VJets" to active_systs in setup.json in order to activate the systs below
Zjets_thsysts = ['d1kappa_EW', 'Z_d2kappa_EW', 'Z_d3kappa_EW', 'd1K_NLO', 'd2K_NLO']
Wjets_thsysts = ['d1kappa_EW', 'W_d2kappa_EW', 'W_d3kappa_EW', 'd1K_NLO', 'd2K_NLO', 'd3K_NLO'] 

scalevar_map = {
    "3pt" : [0, 4, 8],             # case where muF^2 = muR^2
    "7pt" : [0, 1, 3, 4, 5, 7, 8]  # case where muF = muR 
}

scalevar_process = {
    "ggFbb": "7pt",
    "ggFcc": "7pt",
    "VBFbb": "3pt",
    "VBFcc": "3pt",
    "WHbb": "3pt",
    "WHcc": "3pt",
    "ZHbb": "3pt",
    "ZHcc": "3pt",
    "ttH": "7pt"
}

def get_pdf_list(n_var = 103):
    #Collect columns for pdf analysis, sum_weights stored in pickle files
    return [f"weight_pdf_{i}" for i in range(n_var)]
    
def get_scale_list(structure = "7pt"):
    #Collect columns for qcd scale analysis, sum_weights stored in pickle files
    return [f"weight_scalevar_{structure}_{i}" for i in scalevar_map[structure]]
   
def perform_analysis(data, selection, nom_weight, syst_analysis):
    #Select which analysis to perform: QCDScale or PDF
    #Returns the scale factor to be applied to the histogram
    sysdir = "Up" if "Up" in syst_analysis else "Down"
    if "pdf_Higgs" in syst_analysis:
        rel_unc = pdf_analysis(data, nom_weight, selection)
        factor = (1.0 + rel_unc) if sysdir == "Up" else (1.0 - rel_unc)
    elif "scalevar" in syst_analysis:
        if "7pt" in syst_analysis:
            factor = scalevar_analysis(data, nom_weight, selection, "7pt", sysdir)
        elif "3pt" in syst_analysis:
            factor = scalevar_analysis(data, nom_weight, selection, "3pt", sysdir)

    return factor

def pdf_analysis(data, nom_weight, selection, n_var = 103):
    #Perform the PDF uncertainty analysis
    #Returns the relative uncertainty
    pdfweights = []
    for i in range(n_var):
        ri = data[f"sumweight_pdf_{i}"][selection] / data["sum_genWeight"][selection]
        pdfweights.append( data[f"weight_pdf_{i}"][selection] * nom_weight[selection] / ri )

    pdfweights = np.swapaxes(np.array(pdfweights), 0, 1)
    abs_unc = np.linalg.norm((pdfweights - nom_weight[selection].values.reshape(-1, 1)), axis=1)
    rel_unc = np.clip(abs_unc / nom_weight[selection], 0, 1)

    return rel_unc

def scalevar_analysis(data, nom_weight, selection, structure, direction):
    #Perform the QCD Scale uncertainty analysis
    #Returns the scale factor
    r4 = data[f"sumweight_scalevar_{structure}_4"][selection] / data["sum_genWeight"][selection]
    scale4 = data[f"weight_scalevar_{structure}_4"][selection] * nom_weight[selection] / r4

    scaleweights = []
    for var in scalevar_map[structure]:
        if var == 4:
            continue

        ri = data[f"sumweight_scalevar_{structure}_{var}"][selection] / data["sum_genWeight"][selection]
        scaleweights.append( data[f"weight_scalevar_{structure}_{var}"][selection] * nom_weight[selection] / ri )
        
    scaleweights = np.swapaxes(np.array(scaleweights), 0, 1)
    scaleweights = np.max(scaleweights, axis=1) if direction=="Up" else np.min(scaleweights, axis=1)

    sf = scaleweights / scale4

    return sf

def shelve_to_root(input_shelve_path, output_root_path):
    # Ensure outdir exists
    output_root_path.parent.mkdir(parents=True, exist_ok=True)

    # Delete existing file to start fresh for this region
    # (This avoids the errors by ensuring we never 'update' a corrupted or old file)
    if output_root_path.exists():
        print(f"Cleaning up existing file: {output_root_path}")
        output_root_path.unlink()

    # Initialize a fresh ROOT file
    uproot.recreate(output_root_path, compression=None).close()

    for ps in [".dat", ".bak", ".dir"]:
        f = Path(f"FINAL_TEMPLATES{ps}")
        if f.exists():
            print(f"Cleaning up existing file: {f}")
            f.unlink()

    with shelve.open("FINAL_TEMPLATES") as db_out:
        for db_file in list((Path(input_shelve_path)).glob("*.dat")):
            if Path(db_file).exists():
                print(db_file)
                with shelve.open(str(db_file).replace(".dat", "")) as db:
                    for h_name in db:
                        if h_name in db_out:
                            db_out[h_name] = db_out[h_name] + db[h_name]
                        else:
                            db_out[h_name] = db[h_name]

    with uproot.update(output_root_path) as fout:
        if Path("FINAL_TEMPLATES.dat").exists():
            with shelve.open("FINAL_TEMPLATES") as db:
                for h_name in db:
                    fout[h_name] = db[h_name]

def shelve_to_pkl(input_shelve_path, args):

    for ps in [".dat", ".bak", ".dir"]:
        f = Path(f"FINAL_PLOTTING{ps}")
        if f.exists():
            print(f"Cleaning up existing file: {f}")
            f.unlink()

    all_systs = []
    all_reg = []
    all_procs = []
    with shelve.open("FINAL_PLOTTING") as db_out:
        for db_file in list((Path(input_shelve_path)).glob("*.dat")):
            if Path(db_file).exists():
                print(db_file)
                with shelve.open(str(db_file).replace(".dat", "")) as db:
                    for h_name in db:
                        proc = h_name.split("|")[0]
                        reg = h_name.split("|")[1]
                        syst = h_name.split("|")[2]
                        if not proc in all_procs:
                            all_procs.append(proc)
                        if not reg in all_reg:
                            all_reg.append(reg)
                        if not syst in all_systs:
                            all_systs.append(syst)
                        if h_name in db_out:
                            db_out[h_name] = db_out[h_name] + db[h_name]
                        else:
                            db_out[h_name] = db[h_name]

    with shelve.open("FINAL_PLOTTING") as db:
        for region in all_reg:
            for sys in all_systs:
                dict_sys = {}
                for h_name in db:
                    proc = h_name.split("|")[0]
                    reg = h_name.split("|")[1]
                    syst = h_name.split("|")[2]
                    if sys == syst and reg == region:
                        dict_sys[proc] = db[h_name]

                pickle_path = (
                        Path(args.outdir) / f"hists_{args.year}_{region}_msd_{sys}.pkl"
                    ) 
                if pickle_path.exists():
                    print(f"Cleaning up existing file: {pickle_path}")
                    pickle_path.unlink()           
                with pickle_path.open("wb") as f:
                    pickle.dump(dict_sys, f)

def export_h_to_shelve(in_hist, h_name, output_pkl_path):
    # Ensure directory exists
    Path((output_pkl_path+".dat")).parent.mkdir(parents=True, exist_ok=True)
    print("saving: ", output_pkl_path)

    with shelve.open(str(output_pkl_path), writeback=True) as db:
        if h_name in db:
            db[h_name] = db[h_name] + in_hist
        else:
            db[h_name] = in_hist

@functools.lru_cache(maxsize=None)
def eos_exists(path):
    result = subprocess.run(
        ["xrdfs", "root://cmseos.fnal.gov", "stat", path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0

@functools.lru_cache(maxsize=None)
def _trigger_sf_correction(path, year):
    import correctionlib

    return correctionlib.CorrectionSet.from_file(path)[f"jet_trigger_sf_{year}"]


@functools.lru_cache(maxsize=None)
def _trigger_sf_keys(path, year):
    with open(path) as f:
        corr = next(c for c in json.load(f)["corrections"] if c["name"] == f"jet_trigger_sf_{year}")
    return {item["key"] for item in corr["data"]["content"]}


def trigger_sf_weight(path, year, variation, pt, txbb):
    """Per-event jet-trigger SF from a correctionlib file (inputs: systematic, pt, txbb).
    On condor workers the file is transferred into the working directory, so fall back to its name."""
    path = Path(path)
    if not path.exists():
        path = Path(path.name)
    corr = _trigger_sf_correction(str(path), str(year))
    if variation.startswith("JES") and variation not in _trigger_sf_keys(str(path), str(year)):
        raise KeyError(f"{path} has no trigger SF for {variation} ({year})")
    return corr.evaluate(variation, np.asarray(pt, dtype=float), np.asarray(txbb, dtype=float))


def fill_binned_histogram(
    events, region_key, setup, args, systs=["nominal"], template_outfile_path="", plotting_outfile_path=""
):
    samples_qq = setup.get("samples_qq", [])
    
    reg_cfg = setup["categories"][region_key]
    bin_branch = reg_cfg.get("bin_branch", "FatJet0_pt")
    bin_prefix = reg_cfg.get("bin_prefix", "pt")
    bins_list = reg_cfg["bins"]

    obs = setup["observable"]
    axis_var = hist.axis.Regular(obs["nbins"], obs["min"], obs["max"], name=obs["name"], label=obs["name"])
    axis_bin = hist.axis.Variable(np.array(bins_list), name=bin_prefix)  # Replaced axis_pt
    axis_cat = hist.axis.StrCategory(["pass_bb", "pass_cc", "fail", "pass", "inclusive"], name="category")
    axis_flav = hist.axis.IntCategory([0, 1, 2, 3], name="genflavor")

    h_plotting = hist.Hist(axis_var, axis_bin, axis_cat, axis_flav)

    for process_name, data in events.items():
        is_data = "data" in process_name.lower()
        should_split = any(s in process_name for s in samples_qq) and not is_data


        # --- VARIABLE EXTRACTION ---
        var_col = obs["branch_name"]
        pt = data["FatJet0_pt"]

        Txcc = data["FatJet0_ParTPXccVsQCD"]
        Txbb = data["FatJet0_ParTPXbbVsQCD"]
        Txbbxcc = data["FatJet0_ParTPXbbXcc"]

        pt_min, pt_max = cat_pt_range(setup, region_key)
        working_point = setup.get("working_point", 0.82)

        # Robust MET extraction from the parquet record
        met_pt = np.zeros(len(data))
        if "MET" in data.columns:
            met_pt = data["MET"].pt if hasattr(data["MET"], "pt") else data["MET"]

        dphi = np.nan
        if "Photon0_phi" in data.columns and "FatJet0_phi" in data.columns:
            dphi_raw = np.abs(data["Photon0_phi"] - data["FatJet0_phi"])
            dphi = np.where(dphi_raw > np.pi, 2 * np.pi - dphi_raw, dphi_raw)

        var_series = dphi if var_col == "delta_phi_photon_jet" else data[var_col]

        genflavordata = (
            np.zeros(len(data), dtype=np.int8) if is_data else data["GenFlavor"].astype(np.int8)
        )

        # --- SELECTION LOGIC ---
        basic_cuts = (var_series > obs["min"]) & (var_series < obs["max"])

        # Optional per-event rho cut on the observable's rho (setup "rho_cut", e.g. -2.0)
        rho_cut = cat_value(setup, region_key, "rho_cut")
        if rho_cut is not None:
            basic_cuts = basic_cuts & (data[obs["qcdrho"]] < rho_cut)

        pre_selection = basic_cuts & (pt > pt_min) & (pt < pt_max)  #signal categories
        if "zgcr" in region_key:
            # Specific Z-Gamma logic from Gabi's script
            trigger = data["Photon200"] | data["Photon110EB_TightID_TightIso"]
            topo_cuts = (dphi > 2.2) & (met_pt < 50) & (data["Photon0_pt"] > 120)
            pre_selection = basic_cuts & topo_cuts & trigger & (pt > pt_min)
        elif "zmmcr" in region_key:
            # Z(mumu) CR: observable is mll, bin variable is dimuon pair pt
            pre_selection = basic_cuts & (data[bin_branch] > pt_min)

        if "zmmcr" in region_key:
            # Only inclusive category for zmumu CR — no Txbb pass/fail
            selection_dict = {"inclusive": pre_selection}
        else:
            Txcc = data["FatJet0_ParTPXccVsQCD"]
            Txbb = data["FatJet0_ParTPXbbVsQCD"]
            if setup.get("use_modified_disc", False):
                # Modified discriminant: (Xbb+Xcc) / (Xbb+Xcc+QCD+Xcs)
                # Penalises W→cs events in the denominator
                _num = data["FatJet0_ParTPXbb"] + data["FatJet0_ParTPXcc"]
                _den = (_num + data["FatJet0_ParTPQCD"] + data["FatJet0_ParTPXcs"]).replace(0, np.nan)
                Txbbxcc = (_num / _den).fillna(0.0)
            else:
                Txbbxcc = data["FatJet0_ParTPXbbXcc"]

            selection_dict = {
                "pass_bb": pre_selection & (Txbbxcc > working_point) & (Txbb > Txcc),
                "pass_cc": pre_selection & (Txbbxcc > working_point) & (Txcc > Txbb),
                # Optional lower bound on the fail region (setup "fail_min", e.g. 0.4)
                "fail": pre_selection & (Txbbxcc <= working_point) & (Txbbxcc > cat_value(setup, region_key, "fail_min", -1.0)),
                "pass": pre_selection & (Txbbxcc > working_point),
                "inclusive": pre_selection,
            }

        flavor_cuts = {
            "": ((genflavordata == 1) | (genflavordata == 2)),
            "bb": (genflavordata == 3),
            "c": (genflavordata == 2),
            "light": (genflavordata == 1)
        }

        for in_syst in systs:

            is_folder = any(fs in in_syst for fs in folder_systs)
            is_analysis_syst = any(ts in in_syst for ts in analysis_systs)
            weight_syst = in_syst if not is_folder and not is_analysis_syst else "nominal"

            # --- WEIGHTING LOGIC - PER SYST ---
            if not is_data and weight_syst != "nominal" and weight_syst in data.columns:
                # Systematic weights (like btagSF) usually need normalization by sum_genWeight;
                # norm-preserving ones (pileup, PS) by their own sum when the skim stores it
                norm_col = f"sumweight_{weight_syst}"
                denom = data[norm_col] if norm_col in data.columns else data["sum_genWeight"]
                weight_val = data[weight_syst].astype(float) / denom.astype(float)
            else:
                # load_samples already calculated finalWeight (weight / sum_genWeight)
                weight_val = data["finalWeight"].astype(float)

            # Jet-trigger SF (setup "trigger_sf": correctionlib file), MC in jet-triggered categories only
            if setup.get("trigger_sf") and not is_data and not any(k in region_key for k in ("mucr", "zgcr", "zmmcr")):
                # JES-shifted skims use the SF measured with the simulated jet pT shifted by the same source
                sf_var = {"triggerSFUp": "up", "triggerSFDown": "down"}.get(in_syst, in_syst if in_syst.startswith("JES") else "nominal")
                weight_val = weight_val * trigger_sf_weight(setup["trigger_sf"], args.year, sf_var, pt, Txbb)

            # --- FILLING ---
            def fill_h(name, sel, cat, flag_template=False):
                factor = perform_analysis(data, sel, weight_val, in_syst) if is_analysis_syst else np.ones_like(data[bin_branch][sel])
                if args.debug:
                    print(name, in_syst, is_analysis_syst, len(factor), (next(iter(factor), None)))

                if flag_template:
                    h_template = hist.Hist(axis_var, storage=hist.storage.Weight())
                    h_template.fill(
                        var_series[sel],
                        weight=weight_val[sel] * factor,
                    )
                    export_h_to_shelve(h_template, name, template_outfile_path)
                    del h_template
                    gc.collect()

                else:
                    h_plotting.fill(
                        var_series[sel],
                        data[bin_branch][sel],  # using dynamic bin data here
                        category=cat,
                        genflavor=genflavordata[sel],
                        weight=weight_val[sel] * factor,
                    )

            for category, selection in selection_dict.items():
                if args.save_plotting_pkl:
                    if category in axis_cat:
                        fill_h(f"{process_name}|{region_key}|{in_syst}", selection, category)

                if args.save_templates:
                    for i in range(len(bins_list) - 1):
                        bin_cut = (data[bin_branch]  > bins_list[i]) & (data[bin_branch] < bins_list[i+1]) & pre_selection
                        base_name = f"{region_key}_{category}_{bin_prefix}{i+1}_{process_name}"
                        splits = flavor_cuts if should_split else {"": None}

                        for suffix, flavor_mask in splits.items():
                            sel = selection & bin_cut & flavor_mask if flavor_mask is not None else selection & bin_cut
                            name = f"{base_name}{suffix}_{in_syst}"
                            fill_h(name, sel, category, flag_template=True)
            
            if args.save_plotting_pkl:
                name = f"{process_name}|{region_key}|{in_syst}"
                export_h_to_shelve(h_plotting, name, plotting_outfile_path)

    return 