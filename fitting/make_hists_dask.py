#!/usr/bin/env python3
"""
Histogram Maker - Fully Configuration-Driven
Supports: VBF Hbb Analysis, ZGamma Validation Region

Author(s): Gabi Hamilton, Lara Zygala, Cristina Mantilla
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime
import os
import subprocess
import sys

from dask.distributed import Client, as_completed
from lpcjobqueue import LPCCondorCluster

from template_utils import (
    REGION_MAP,
    cat_pt_range,
    cat_region,
    cat_value,
    expand_systematics,
    incomplete_folders,
    is_folder_syst,
    year_systs,
    get_pdf_list,
    get_scale_list,
    scalevar_process,
    Zjets_thsysts,
    Wjets_thsysts,
    eos_exists,
    fill_binned_histogram
)

def set_xrootd_env():
    #set environment within condor node
    os.environ["XRD_STREAMTIMEOUT"] = "1200"
    os.environ["XRD_REQUESTTIMEOUT"] = "1200"
    os.environ["XRD_TIMEOUTRESOLUTION"] = "15"
    os.environ["XRD_CONNECTIONRETRY"] = "10"
    os.environ["XRD_CONNECTIONWINDOW"] = "1200"

def xrdcp_file(file, eos_path, redirector):
    #send files to eos area
    subprocess.run(["xrdfs", str(redirector), "mkdir", "-p", str(eos_path).replace("/eos/uscms","")])
    subprocess.run(["xrdcp", "-fr", str(file), f"{redirector}{eos_path}",])

def submit_task(process, dataset, data_dir, load_cols, region, region_key, variation, pq_filters, do_loadsys_sumw, scalevar_structure, setup, args, syst, template_outfile, plotting_outfile, eos_path):
    set_xrootd_env()

    import utils
    events = utils.load_samples(
        data_dir=data_dir,
        samples={process: [dataset]},
        columns=load_cols,
        region=region,
        variation=variation,
        filters=pq_filters,
        load_sys_sumweights=do_loadsys_sumw,
        scalevar_structure=scalevar_structure,
        local_search_transfer=True
    )

    # load_samples only prints "Skipping" when a file or column cannot be read: make that a failed task
    if not events:
        raise RuntimeError(f"no events loaded for {dataset} {variation} {region_key}")
    # get_sum_genweights falls back to 1 when a pickle has no sum of generator weights (e.g. overwritten
    # by a variation job): the MC would not be normalised
    for name, df in events.items():
        if "data" not in name.lower() and "sum_genWeight" in df and len(df) and (df["sum_genWeight"] == 1).all():
            raise RuntimeError(f"no sum of generator weights for {dataset}: check its pickles")
    if events:
        fill_binned_histogram(
            events,
            region_key,
            setup,
            args,
            systs=syst,
            template_outfile_path=template_outfile,
            plotting_outfile_path=plotting_outfile
        )

    redirector = "root://cmseos.fnal.gov/"
    template_eos_path = f"{eos_path}/FITTING_TEMPLATES/"
    plotting_eos_path = f"{eos_path}/PLOTTING_PICKLES/"
    if Path(str(template_outfile)+".dat").exists():
        xrdcp_file(f"{template_outfile}.dat", template_eos_path, redirector)
        xrdcp_file(f"{template_outfile}.bak", template_eos_path, redirector)
        xrdcp_file(f"{template_outfile}.dir", template_eos_path, redirector)
    if Path(str(plotting_outfile)+".dat").exists():
        xrdcp_file(f"{plotting_outfile}.dat", plotting_eos_path, redirector)
        xrdcp_file(f"{plotting_outfile}.bak", plotting_eos_path, redirector)
        xrdcp_file(f"{plotting_outfile}.dir", plotting_eos_path, redirector)
    
    return None

def main(args):
    with Path(args.setup).open() as f:
        setup = json.load(f)
    with Path("pmap_run3.json").open() as f:
        pmap = json.load(f)
        
    do_BDT_regions = setup.get("do_BDT_regions", False)
    obs_name = setup["observable"]["name"]  # e.g., "msd"

    tasks = []

    for region_key, reg_cfg in setup["categories"].items():
        print("\n" + "=" * 50)
        print(f"STARTING REGION: {region_key}")
        print("=" * 50)

        # Define columns to load
        cols = [
            "weight",
            "FatJet0_pt",
            "FatJet0_msd",
            "FatJet0_ParTPXbbVsQCD",
            "FatJet0_ParTPXccVsQCD",
            "FatJet0_ParTPXbbXcc",
            "GenFlavor"
        ]
        if setup.get("use_modified_disc", False):
            # Raw ParT probabilities needed to compute modified discriminant on-the-fly
            cols += [
                "FatJet0_ParTPXbb",
                "FatJet0_ParTPXcc",
                "FatJet0_ParTPQCD",
                "FatJet0_ParTPXcs",
            ]

        # Ensure the dynamic bin branch is loaded
        bin_branch = reg_cfg.get("bin_branch", "FatJet0_pt")
        if bin_branch not in cols:
            cols.append(bin_branch)

        obs_branch = setup["observable"]["branch_name"]
        if obs_branch not in cols:
            cols.append(obs_branch)

        # Optional per-event rho cut (setup "rho_cut") needs the rho column
        if cat_value(setup, region_key, "rho_cut") is not None and setup["observable"]["qcdrho"] not in cols:
            cols.append(setup["observable"]["qcdrho"])

        # ------------------------------------------------------------------
        # Build loose PyArrow row filters from the setup config.
        # These are applied at read time (predicate pushdown) — rows that
        # fail are never loaded into RAM, which is critical for large MC
        # samples like GJets that have O(100M) events in the parquet.
        # Use slightly looser cuts than the analysis selection so we don't
        # accidentally lose events at bin edges.
        # ------------------------------------------------------------------
        pq_filters = [
            ("FatJet0_msd", ">=", float(setup["observable"]["min"])),
            ("FatJet0_msd", "<=", float(setup["observable"]["max"])),
            ("FatJet0_pt",  ">=", cat_pt_range(setup, region_key)[0]),
            ("FatJet0_pt",  "<=", cat_pt_range(setup, region_key)[1]),
        ]

        # Determine Data Stream (e.g., EGammadata for zgamma)
        data_map_key = "Jetdata"
        if "zg" in region_key:
            data_map_key = "EGammadata"
            cols += [
                "Photon0_pt",
                "Photon0_phi",
                "FatJet0_phi",
                "MET",
                "Photon200",
                "Photon110EB_TightID_TightIso",
            ]
            # Photon0_pt > 120 is the analysis cut; pre-filter at 100 to
            # keep a small margin while cutting ~90% of low-pT GJets rows.
            pq_filters.append(("Photon0_pt", ">=", 100.0))
        elif "mu" in region_key:    #refactor for zmumu
            data_map_key = "Muondata"

        do_folder_systs = ["nominal"]
        col_systs = []
        if setup.get("do_systematics"):
            active_syst = expand_systematics(setup.get("active_systematics", []), args.year)
            col_systs = [f"{s}{var}" for s in active_syst if not is_folder_syst(s) and s not in ["pdf_Higgs", "QCDScale", "VJets"] and s not in year_systs for var in ("Up", "Down")]
            col_systs.extend([f"{s}_{args.year}{var}" for s in active_syst if s in year_systs for var in ("Up", "Down")])
            do_folder_systs = ["nominal"] + [f"{s}{var}" for s in active_syst if is_folder_syst(s) for var in ("Up", "Down")]

        for variation in do_folder_systs:
            if args.debug:
                if not variation == "nominal":
                    continue
            print(f"\n>>> Running Energy Variation Systematic Pass: {variation}")

            for process, datasets in pmap.items():
                isRealData = "data" in process.lower()
                if isRealData and (process != data_map_key or variation != "nominal"):
                    continue

                col_systs_proc, syst_loop = [], []
                do_loadsys_sumw = False
                if setup.get("do_systematics") and not isRealData:
                    col_systs_proc, syst_loop = col_systs.copy(), col_systs.copy()
                    if process in scalevar_process:
                        do_loadsys_sumw = True
                        if "pdf_Higgs" in active_syst:
                            col_systs_proc.extend(get_pdf_list(103))
                            syst_loop.extend(["pdf_HiggsUp", "pdf_HiggsDown"])
                        if "QCDScale" in active_syst:
                            col_systs_proc.extend(get_scale_list(scalevar_process[process]))
                            syst_loop.extend([f"scalevar{scalevar_process[process]}Up", f"scalevar{scalevar_process[process]}Down"])

                    #Our submission files technically only run over vjets files (HadLO + LepNLO) that get corrected, so the pmap should be ok
                    if "VJets" in active_syst:
                        if process == "Zjets":
                            for zsyst in Zjets_thsysts:
                                col_systs_proc.extend([f"{zsyst}Up", f"{zsyst}Down"])
                                syst_loop.extend([f"{zsyst}Up", f"{zsyst}Down"])
                        elif process == "Wjets":
                            for wsyst in Wjets_thsysts:
                                col_systs_proc.extend([f"{wsyst}Up", f"{wsyst}Down"])
                                syst_loop.extend([f"{wsyst}Up", f"{wsyst}Down"])

                load_cols = cols
                if variation == "nominal" and not isRealData:
                    # triggerSFUp/Down are computed from pT and TXbb (template_utils), not stored columns
                    load_cols = cols + [c for c in col_systs_proc if not c.startswith("triggerSF")]

                all_systs = ["nominal"] + syst_loop if variation == "nominal" else [variation]

                for dataset in datasets:

                    # query skim directory so we only create tasks for year + dataset + variation combos that exist
                    data_dir = Path(args.data_dir) if args.data_dir else Path(
                        f"/eos/uscms/store/group/lpchbbrun3/skims/{args.tag}/{args.year}"
                    )
                    region = cat_region(setup, region_key) if not do_BDT_regions or "cr" in region_key else f"{cat_region(setup, region_key)}-BDT"
                    search_path = Path(data_dir / dataset /  "parquet" / variation / region)

                    if not eos_exists(str(search_path).replace("/eos/uscms", "")):
                        if args.debug:
                            print("DOESN'T EXIST: ", search_path)
                        continue

                    if args.debug:
                        if len(tasks) > 15:
                            break

                    template_db = f"fitting_{args.year}_{region_key}_{process}_{dataset}_{variation}_{obs_name}_shelved"
                    plotting_db = f"plotting_{args.year}_{region_key}_{process}_{dataset}_{variation}_{obs_name}_shelved"
                    tmp_eos_output = f"/store/group/lpchbbrun3/{os.getlogin()}" + (f"/{args.eos_tag}" if args.eos_tag else "")
                    if args.debug:
                        print(template_db)

                    tasks.append({"process": process, 
                                "dataset": dataset, 
                                "data_dir": data_dir,
                                "load_cols" : load_cols, 
                                "region" : region, 
                                "region_key" : region_key, 
                                "variation" : variation, 
                                "pq_filters" : pq_filters, 
                                "do_loadsys_sumw" : do_loadsys_sumw, 
                                "scalevar_structure" : scalevar_process[process] if do_loadsys_sumw else "", 
                                "setup" : setup, 
                                "args" : args, 
                                "syst" : all_systs, 
                                "template_outfile" : template_db if args.save_templates else "",
                                "plotting_outfile" : plotting_db if args.save_plotting_pkl else "",
                                "eos_path" : tmp_eos_output
                                })

    if args.only:
        tasks = [t for t in tasks if args.only in (t["template_outfile"] or t["plotting_outfile"])]
    print(f"|{datetime.now()}| Number of tasks to submit: {len(tasks)}")
    if tasks:
        gaps = incomplete_folders(tasks[0]["data_dir"], [(t["dataset"], t["variation"]) for t in tasks])
        for dataset, variation, n_jobs, n_missing in gaps:
            print(f"Incomplete skim: {dataset} {variation}: {n_missing} of {n_jobs} files missing")
        if any(n_missing > 0.05 * n_jobs for *_, n_jobs, n_missing in gaps) and not args.allow_incomplete:
            raise RuntimeError("skim folders with more than 5 % of their files missing (--allow-incomplete to continue)")
    if args.local:
        # run the selected tasks in this process (no condor cluster), e.g. to redo a single failed task;
        # on workers utils.py is shipped next to this script, locally it lives in ../src/hbb
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "hbb"))
        for task in tasks:
            print(f"|{datetime.now()}| Running locally: {task['template_outfile']}")
            # shelves are written in the working directory and added to existing entries:
            # remove leftovers of an earlier local run of the same task first
            for base in (task["template_outfile"], task["plotting_outfile"]):
                for ext in (".dat", ".dir", ".bak", ".db"):
                    if base and Path(f"{base}{ext}").exists():
                        Path(f"{base}{ext}").unlink()
            submit_task(**task)
        return
    input_files = ["../.env", "../src/hbb/utils.py", "../src/hbb/common_vars.py", "template_utils.py"]
    if setup.get("trigger_sf"):
        input_files.append(setup["trigger_sf"])  # read by template_utils.trigger_sf_weight on the workers
    cluster = LPCCondorCluster(
         transfer_input_files=input_files,
        log_directory=f"/uscmst1b_scratch/lpc1/3DayLifetime/{os.getlogin()}",
        memory="14GB",  # Necessary for some 2024 QCD datasets, can get away with smaller for other years
        # job_script_prologue=[]
    )
    if args.debug:
        print(cluster.job_script())

    cluster.adapt(minimum=50, maximum=100)

    print(f"|{datetime.now()}| Opening Client")

    with Client(cluster, timeout="120s", heartbeat_interval="20s") as client:
        print(f"|{datetime.now()}| Waiting For Workers")
        client.wait_for_workers(1)

        print(f"|{datetime.now()}| Submitting Tasks Now")
        futures = [
            client.submit(submit_task, **task, pure=False)
            for task in tasks
        ] 
        future_to_task = dict(zip(futures, tasks))

        n_done = 0
        n_failed = 0

        for future in as_completed(futures):
            try:
                future.result()
                n_done += 1
            except Exception as exc:
                n_failed += 1
                task = future_to_task[future]
                print(f"\nTask failed:")
                print(f"Task: {task['template_outfile']}")
                print(f"Exception: {exc!r}\n")

            if (n_done + n_failed) % 100 == 0:
                print(f"|{datetime.now()}| Finished {n_done + n_failed}/{len(futures)}")

        print(f"|{datetime.now()}| All Tasks Completed, Closing Client")
        client.close()
    
    cluster.close()
    print(f"|{datetime.now()}| Cluster and Client Closed")

    print(f"|{datetime.now()}| Finished, Exit Singularity and Run the Following to Collect Histograms:")
    out_cmd = [
        "python collect_hists.py",
        f"--year {args.year}",
        {f'--tag {args.tag}' if args.tag else ''},
    ]
    print(f"python collect_hists.py --year {args.year} {f'--tag {args.tag}' if args.tag else ''} {f'--outdir {args.outdir}' if args.outdir else ''} {'--save-templates' if args.save_templates else ''} {'--save-plotting-pkl' if args.save_plotting_pkl else ''}") 
    
    print(f"\n\nClean Your EOS Directories If You Would Like To Run Again")

if __name__ == "__main__":
    tick = datetime.now()
    parser = argparse.ArgumentParser(description="Unified Histogram Maker for Signal and CR")
    parser.add_argument("--year", required=True, choices=["2022", "2022EE", "2023", "2023BPix", "2024", "2025", "2026"])
    parser.add_argument("--tag", default=None, help="Tag for the skims directory (e.g., 26Feb03). Required if --data-dir is not provided.")
    parser.add_argument("--setup", required=True, help="Path to setup.json file")
    parser.add_argument("--outdir", default="results", help="Directory to save ROOT files")
    parser.add_argument("--save-templates", action="store_true", help="Actually write the ROOT file")
    parser.add_argument("--save-plotting-pkl", action="store_true", help="Actually write the PKL file")
    parser.add_argument("--debug", action="store_true", help="Enter debug mode")
    parser.add_argument("--eos-tag", default=None,
                        help="Write shelves to /store/group/lpchbbrun3/<user>/<eos-tag>/ (default: no subdir)")
    parser.add_argument(
        "--data-dir", default=None,
        help="Override the full path to the parquet directory for this year, "
             "e.g. /eos/uscms/store/group/lpchbbrun3/gmachado/Test_v15/2024 "
             "Skips the --tag-based path construction.",
    )

    parser.add_argument("--only", default=None, help="Keep only tasks whose shelve name contains this string")
    parser.add_argument("--allow-incomplete", action="store_true", help="Continue if skim folders miss more than 5%% of their files")
    parser.add_argument("--local", action="store_true", help="Run the tasks in this process instead of on a condor cluster")
    args = parser.parse_args()

    if args.tag is None and args.data_dir is None:
        parser.error("--tag is required when --data-dir is not provided.")

    main(args)

    print("Total Processing Time: ", datetime.now() - tick )
