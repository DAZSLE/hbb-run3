"""
Common functions for processors.
"""

from __future__ import annotations

# In src/hbb/utils.py
import pickle
import warnings
from pathlib import Path
import subprocess

import awkward as ak
import numpy as np
import pandas as pd
import pyarrow as pa
from coffea.analysis_tools import PackedSelection

P4 = {
    "eta": "Eta",
    "phi": "Phi",
    "mass": "Mass",
    "pt": "Pt",
}

def add_selection(
    name: str,
    sel: np.ndarray,
    selection: PackedSelection,
    cutflow: dict,
    isData: bool,
    genWeights: ak.Array = None,
):
    """adds selection to PackedSelection object and the cutflow dictionary"""
    if isinstance(sel, ak.Array):
        sel = sel.to_numpy()

    selection.add(name, sel.astype(bool))
    cutflow[name] = (
        np.sum(selection.all(*selection.names))
        if isData
        # add up genWeights for MC
        else np.sum(genWeights[selection.all(*selection.names)])
    )


def check_selector(sample: str, selector: str | list[str]):
    if not isinstance(selector, (list, tuple)):
        selector = [selector]

    for s in selector:
        if s.endswith("?"):
            if s[:-1] == sample:
                return True
        elif s.startswith("*"):
            if s[1:] in sample:
                return True
        else:
            if sample.startswith(s):
                return True

    return False

def accumulate(outdict, name, _in):
    if name not in outdict:
        outdict[name] = _in
    else:
        outdict[name] += _in  
    return outdict

def get_sum_genweights(data_dir: Path, dataset: str, load_sys_sumweights: bool = False, scalevar_structure: str = "7pt", local_search_transfer = False) -> float:
    """
    Get the sum of genweights for a given dataset.
    :param data_dir: The directory where the datasets are stored.
    :param dataset: The name of the dataset to get the genweights for.
    :return: The sum of genweights for the dataset.
    """
    total_sumw = 0
    syst_sumw = {}
    normpres_sumw = {}

    scalevar_map = {
        "3pt" : [0, 4, 8],             # case where muF^2 = muR^2
        "7pt" : [0, 1, 3, 4, 5, 7, 8]  # case where muF = muR 
    }

    try:
        # Load the genweights from the pickle file
        search_path = Path(data_dir / dataset / "pickles")
        if local_search_transfer:
            if Path("./local_pickle/").is_dir():
                subprocess.run(["rm", "-r", "./local_pickle/"])
            xrd_path = str(search_path).replace("/eos/uscms", "")
            copied = xrdcp_to_local(xrd_path, "./local_pickle/")
            search_path = Path("local_pickle/pickles")
            if not copied:
                return None

        for pickle_file in list(search_path.glob("*.pkl")):
            with Path(pickle_file).open("rb") as file:
                out_dict = pickle.load(file)
            # The sum of weights is stored in the "sumw" key
            # You can access it like this:
            for key in out_dict:
                sumw = next(iter(out_dict[key]["nominal"]["sumw"].values()))
            total_sumw += sumw

            # sums of the common weights for the norm-preserving variations (newer skims only)
            for key in out_dict:
                for n_sumw, sumw in out_dict[key]["nominal"].get("sumw_normpres", {}).items():
                    accumulate(normpres_sumw, n_sumw, sumw)

            if load_sys_sumweights:
                for i in range(103):
                    for key in out_dict:

                        n_sumw = f"sumweight_pdf_{i}"
                        sumw = out_dict[key]["nominal"]["sumw_pdf"][n_sumw]
                    accumulate(syst_sumw, n_sumw, sumw)

                for i in scalevar_map[scalevar_structure]:
                    for key in out_dict:
                        n_sumw = f"sumweight_scalevar_{scalevar_structure}_{i}"
                        sumw = out_dict[key]["nominal"]["sumw_scalevar"][n_sumw]
                    accumulate(syst_sumw, n_sumw, sumw)

    except:
        warnings.warn(
            f"Error loading genweights for dataset: {dataset}. Skipping.",
            category=UserWarning,
            stacklevel=2,
        )
        total_sumw = 1
    # Norm-preserving variations (pileup, PS): divide them by sumweight_<var> instead of sum_genWeight,
    # sumweight_<var> = sum_genWeight * S(var) / S(nominal), so that each keeps the nominal total.
    if normpres_sumw.get("nominal"):
        for n_sumw, sumw in normpres_sumw.items():
            if n_sumw != "nominal":
                syst_sumw[f"sumweight_{n_sumw}"] = total_sumw * sumw / normpres_sumw["nominal"]
    # print(f"Total sum of weights for all pickles for {dataset}: {total_sumw}")
    return total_sumw, syst_sumw

# --- Shared 2024 MC for 2025/2026 (TEMPORARY: remove once 2025/2026 MC exists) ---
SHARED_MC_SOURCE_YEAR = "2024"
SHARED_MC_TARGET_YEARS = ("2025", "2026")
EVENT_ID_COLUMNS = ["run", "luminosityBlock", "event"]


def _get_lumi():
    try:
        from hbb.common_vars import LUMI
    except ImportError:  # condor workers that only receive utils.py + common_vars.py
        from common_vars import LUMI
    return LUMI


def mc_split_mask(run, lumi, event, half):
    """Deterministic 50/50 split of MC events by (run + lumi + event) parity.

    Each id is reduced mod 2 before summing, so uint32/uint64 skim dtypes need no cast.
    Floats are rejected: event numbers exceed 2**53, so a float column has lost the low bit.
    """
    parity = 0
    for name, ids in (("run", run), ("luminosityBlock", lumi), ("event", event)):
        ids = np.asarray(ids)
        if not np.issubdtype(ids.dtype, np.integer):
            raise TypeError(f"{name} must be an integer column for the MC split, got {ids.dtype}")
        parity = parity + (ids % 2)
    return parity % 2 == half


def get_mc_split_config(year: str | None, split_shared_mc: bool):
    """Return (source_year, split_half, weight_scale) for the MC of ``year``.

    split_shared_mc=True:
      2024        -> 2024 MC, parity half 0, x2 (recover the full 2024 yield)
      2025, 2026  -> 2024 MC, parity half 1, x2 x LUMI[year] / LUMI[2024]
    split_shared_mc=False: every year uses its own full MC; 2025/2026 raise (no MC of their own).
    """
    if year in SHARED_MC_TARGET_YEARS:
        if not split_shared_mc:
            raise ValueError(
                f"{year} has no MC of its own: pass split_shared_mc=True to use half of the "
                f"{SHARED_MC_SOURCE_YEAR} MC (the other half then goes to {SHARED_MC_SOURCE_YEAR})."
            )
        lumi = _get_lumi()
        return SHARED_MC_SOURCE_YEAR, 1, 2.0 * lumi[year] / lumi[SHARED_MC_SOURCE_YEAR]
    if year == SHARED_MC_SOURCE_YEAR and split_shared_mc:
        return year, 0, 2.0
    return year, None, 1.0

def load_samples(
    data_dir: Path,
    samples: dict[str, str],
    columns: list[str],
    region: str,
    extra_columns: dict[str] = None,
    filters: list[tuple[str, str, str]] = None,
    variation: str = None,
    load_sys_sumweights: bool = False,
    scalevar_structure: str = "7pt",
    local_search_transfer = False,
    year: str = None,
    split_shared_mc: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Load samples from a specified directory and return them as a dictionary.
    :param data_dir: The directory where the datasets are stored.
    :param samples: A dictionary where keys are process names and values are all the datasets corresponding to that process.
    :param columns: A list of columns to load from the datasets.
    :param region: The region to load the parquets from (e.g., "signal-all")
    :param extra_columns: A dictionary where keys are dataset names and values are lists of additional columns to load for that dataset.
    :param filters: A list of filters to apply when loading the datasets.
    :param year: Year being processed; only needed with split_shared_mc.
    :param split_shared_mc: If True, 2024 MC is split 50/50 by event parity: 2024 keeps half 0,
        2025/2026 read the 2024 MC directory and keep half 1, each rescaled to its own lumi.
    :return: A dictionary with dataset/sample names as keys and DataFrames as values.
    """
    events_dict = {}
    for process, datasets in samples.items():
        is_mc = "data" not in process
        mc_dir, split_half, weight_scale = data_dir, None, 1.0
        if is_mc and (split_shared_mc or year in SHARED_MC_TARGET_YEARS):
            source_year, split_half, weight_scale = get_mc_split_config(year, split_shared_mc)
            if source_year != year:
                if Path(data_dir).name != year:
                    raise ValueError(
                        f"cannot locate the {source_year} MC: data_dir {data_dir} does not end in /{year}"
                    )
                mc_dir = Path(data_dir).parent / source_year
            print(
                f"[shared MC] {year} {process}: reading MC from {mc_dir}, "
                f"keeping parity half {split_half}, weights x {weight_scale:.4f}"
            )
        events_list = []
        for dataset in datasets:
            columns_to_load = list(columns)
            if extra_columns and dataset in extra_columns:
                columns_to_load += extra_columns[dataset]
            if split_half is not None:
                columns_to_load += [c for c in EVENT_ID_COLUMNS if c not in columns_to_load]
            dataset_dir = mc_dir if is_mc else data_dir

            # Uncomment to debug
            # print(f"Loading dataset: {dataset}")
            # print(f"Looking in: {data_dir / dataset / 'parquet' / f'{region}*.parquet'}")
            # print(list(Path(data_dir / dataset / "parquet").glob(f'{region}*.parquet')))
            # print(f"Columns to load: {columns_to_load}")

            search_path = Path(dataset_dir / dataset / "parquet" / "nominal" / region)
            if variation:
                search_path = Path(dataset_dir / dataset /  "parquet" / variation / region)

            if local_search_transfer:
                if Path("./local_parquet/").is_dir():
                    subprocess.run(["rm", "-r", "./local_parquet/"])
                xrd_path = str(search_path).replace("/eos/uscms", "")
                copied = xrdcp_to_local(xrd_path, "./local_parquet/")
                if not copied:
                    # skip only this dataset, so a process listing several years' datasets still loads
                    continue
                search_path = Path(f"./local_parquet/{region}")

            print(f"\n[DEBUG] Script is searching in path: {search_path}\n")
            try:
                # Use os.listdir() which can be more robust on network filesystems
                if search_path.exists():
                    file_list = [f for f in search_path.iterdir() if f.name.endswith(".parquet")]
                    # print(f"[DEBUG] Found files with os.listdir: {file_list}")
                else:
                    print(f"[DEBUG] Path does not exist: {search_path}")
                    file_list = []

                # If no files were found, skip to the next dataset
                if not file_list:
                    warnings.warn(
                        f"No parquet files found in {search_path}. Skipping dataset {dataset}.",
                        stacklevel=2,
                    )
                    continue

                events = pd.read_parquet(
                    file_list,
                    filters=filters,
                    columns=columns_to_load,
                )
            except pa.lib.ArrowInvalid as e:
                warnings.warn(f"ArrowInvalid error: {e}. Skipping dataset {dataset}.", stacklevel=2)
                print("List of columns attempted to load: ", columns_to_load)
                print(
                    "List of files available: ",
                    list(Path(data_dir / dataset / "parquet").glob(f"{region}*.parquet")),
                )
                continue
            except:
                print(f"Error loading dataset: {dataset}. Skipping.")
                print(
                    "List of files available: ",
                    list(Path(data_dir / dataset / "parquet").glob(f"{region}*.parquet")),
                )
                continue

            if "data" not in process:
                # For MC datasets, we need to normalize the weights
                sum_genweights, syst_sumweights = get_sum_genweights(dataset_dir, dataset, load_sys_sumweights, scalevar_structure, local_search_transfer)
                print(f"Using sum_genweights for {dataset}: {sum_genweights}")

                events["weight_nonorm"] = events["weight"]
                events["finalWeight"] = events["weight"] / sum_genweights
                events["sum_genWeight"] = sum_genweights

                for n_sumw in syst_sumweights:
                    if load_sys_sumweights or not n_sumw.startswith(("sumweight_pdf_", "sumweight_scalevar_")):
                        events[n_sumw] = syst_sumweights[n_sumw]

                if split_half is not None:
                    missing = [c for c in EVENT_ID_COLUMNS if c not in events.columns]
                    if missing:
                        raise KeyError(f"{dataset}: skim has no {missing}; re-skim with event ids to split the MC")
                    n_before = len(events)
                    events = events[
                        mc_split_mask(events["run"].values, events["luminosityBlock"].values,
                                      events["event"].values, split_half)
                    ].copy()
                    # scale every weight column (systematic weights are read directly in template_utils);
                    # sum_genWeight / sumweight_* denominators stay those of the full sample
                    wcols = [c for c in events.columns if c.startswith("weight") or c == "finalWeight"]
                    events[wcols] = events[wcols] * weight_scale
                    print(f"[shared MC] {dataset}: kept {len(events)}/{n_before} events (half {split_half})")
            else:
                # For data, we just keep the weight as is
                events["weight_nonorm"] = events["weight"]
                events["finalWeight"] = events["weight"]

            # Add the DataFrame to the dictionary with the dataset name as the key
            events_list.append(events)
            print(f"Loaded {dataset: <50}: {len(events)} entries")

        # Combine all DataFrames for the process/sample
        # print(events_list)

        if events_list:
            events_dict[process] = pd.concat(events_list)
        else:
            warnings.warn(
                f"No valid events loaded for process {process}.", category=UserWarning, stacklevel=2
            )

    return events_dict

def xrdcp_to_local(eos_path, local_dir, missing_ok = True):
    Path(local_dir).mkdir(parents=True, exist_ok=True)
    cmd = [
        "xrdcp",
        "-fr", 
        f"root://cmseos.fnal.gov/{eos_path}",
        str(local_dir),
    ]
    result = subprocess.run(cmd, 
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,)
    if result.returncode != 0:
        msg = (
            f"xrdcp failed with exit code {result.returncode}\n"
            f"Command: {' '.join(cmd)}\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}"
        )

        if missing_ok:
            warnings.warn(msg)
            return False

        raise RuntimeError(msg)

    return True
