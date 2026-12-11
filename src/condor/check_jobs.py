"""
Checks that there is an output for each job submitted.

Author: Raghav Kansal
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from colorama import Fore, Style
import functools

from hbb import run_utils
from hbb.corrections import mupt_variations, egm_variations
from hbb.jerc_eras import jerc_variations, jes_reducedsources

MC_NO_VAR = ["QCD", "GJ"]

def print_red(s):
    return print(f"{Fore.RED}{s}{Style.RESET_ALL}")


def main(args):
    eosdir = f"{args.location}/{args.tag}/{args.year}/"
    samples = Path(eosdir).iterdir()
    
    jes_sources = [i for i in jes_reducedsources["correlated"] + jes_reducedsources["both"]] + [f"{i}_{args.year[:4]}" for i in jes_reducedsources["uncorrelated"] + jes_reducedsources["both"]]

    total_variations = (
        ["_nominal"]
        + [f"_{var}_{dir}" for x in jerc_variations for var in ([x] if x != "JES" else (f"{x}_{source}" for source in jes_sources)) for dir in ["Up", "Down"]]
        + [f"_{var}_{dir}" for var in mupt_variations for dir in ["Up", "Down"]]
        + [f"_{var}_{dir}" for var in egm_variations for dir in ["Up", "Down"]]
    )
    
    def remove_variation(s_in):
        return functools.reduce(lambda s, sub: str(s).replace(sub, ''), total_variations, s_in)

    jdls = [jdl for jdl in Path(f"condor/{args.tag}/").iterdir() if jdl.suffix == ".jdl"]
    x = [ # list of dataset names
            "_".join(str(remove_variation(jdl)).split("/")[-1].split("_")[1:-1]) # Should be the dataset name
            for jdl in jdls
            if str(jdl).split("/")[-1].split("_")[0] == args.year # Should be the year
        ]
    condor_samples = list(set(x))
    # print(x[0])
    # print(list(set(x)))
    # print("-------------------")

    # jdl_test = str(jdls[2000])
    # print("1:\t", jdl_test )
    # print("2:\t", functools.reduce(lambda s, sub: s.replace(sub, ''), total_variations, jdl_test))
    # print("3:\t", str(jdl_test ).split("_"))
    # print("4:\t", str(jdl_test ).split("/"))
    # print("5:\t", str(jdl_test ).split("_")[1].split("/"))
    # print("6:\t", str(jdl_test ).split("/")[-1].split("_")[0]) # Should be the year
    # print("7:\t", str(functools.reduce(lambda s, sub: s.replace(sub, ''), total_variations, jdl_test) )[:-4].split("_")[-1]) # Should be the job int
    # print("8:\t", int(str(functools.reduce(lambda s, sub: s.replace(sub, ''), total_variations, jdl_test) )[:-4].split("_")[-1])) # Should be the job int
    # print("9:\t", str(jdl_test ).split("_")[1].split("/")[-1]) # Should be the year
    # print("10:\t", "_".join(str(functools.reduce(lambda s, sub: s.replace(sub, ''), total_variations, jdl_test) ).split("/")[-1].split("_")[1:-1])) # Should be the dataset name

    # return
    jdl_dict = {}
    for sample in condor_samples if args.check_condor_samples else samples:
        # extract the sample name
        s = str(sample).split("/")[-1]

        x = [
            int(str(remove_variation(jdl))[:-4].split("_")[-1])
            for jdl in jdls
            if str(jdl).split("/")[-1].split("_")[0] == args.year
            and "_".join(str(remove_variation(jdl)).split("/")[-1].split("_")[1:-1]) == s
        ]
        njobs_list = list(set(x))
        # print(x[0])
        # print(list(set(x)))
        # print("-------------------")
        # get number of jdl (submission files)
        if len(njobs_list) > 0:
            jdl_dict[s] = np.sort(njobs_list)[-1] + 1

    running_jobs = []
    if args.check_running:
        os.system("condor_q | awk '{print $9}' > running_jobs.txt")
        with Path("running_jobs.txt").open() as f:
            lines = f.readlines()

        running_jobs = [s[:-4] for s in lines if s.endswith(".sh\n")]

    missing_files = []
    err_files = []

    for sample, n_jdls in jdl_dict.items():
        print(f"Checking {sample}")
        
        for var in ["_nominal"] if (any(mc in sample for mc in MC_NO_VAR) or "_Run" in sample) else total_variations:

            ### CHECK PARQUETS
            print(f"{eosdir}/{sample}/parquet/{var.replace('_','')}/signal-vh")
            if not Path(f"{eosdir}/{sample}/parquet/{var.replace('_','')}/signal-vh").exists():
                print_red(f"No parquet directory for {sample} Variation {var}!")

                # if no parquet directory exists, append all possible files
                for i in range(n_jdls):
                    if f"{args.year}_{sample}_{i}{var}" in running_jobs:
                        print(f"Job #{i} Variation {var} for sample {sample} is running.")
                        continue

                    jdl_file = f"condor/{args.tag}/{args.year}_{sample}_{i}{var}.jdl"
                    err_file = f"condor/{args.tag}/logs/{args.year}_{sample}_{i}{var}.err"
                    missing_files.append(jdl_file)
                    err_files.append(err_file)

                    if args.submit_missing:
                        os.system(f"condor_submit {jdl_file}")

                # and go to the next sample
                continue

        outs_parquet = {
            var : [ int(str(out).split("/")[-1].split(".")[0].replace("part","")) for out in Path(f"{eosdir}/{sample}/parquet/{var.replace('_','')}/signal-vh").glob("*.parquet") ]
            for var in total_variations
        }
        # print(f"Out parquets: {outs_parquet}")

        if not Path(f"{eosdir}/{sample}/pickles").exists():
            print_red(f"No pickles directory for {sample}!")
            continue

        ### CHECK PICKLES
        outs_pickles = [
            int(str(out).split(".")[0].split("_")[-1])
            for out in Path(f"{eosdir}/{sample}/pickles").glob("*.pkl")
        ]

        # print(f"Out pickles: {outs_pickles}")

        for i in range(jdl_dict[sample]):
            if f"{args.year}_{sample}_{i}_nominal" in running_jobs:
                print(f"Job #{i} for sample {sample} is running.")
                continue
            
            jdl_file = f"condor/{args.tag}/{args.year}_{sample}_{i}_nominal.jdl"
            err_file = f"condor/{args.tag}/logs/{args.year}_{sample}_{i}_nominal.err"
            if i not in outs_pickles:

                print_red(f"Missing output pickle #{i} for sample {sample}")
                if Path(jdl_file).is_file() and not jdl_file in missing_files:
                    missing_files.append(jdl_file)
                    err_files.append(err_file)
                # print(missing_files)

                if args.submit_missing:
                    os.system(f"condor_submit {jdl_file}")
                    
            elif i not in outs_parquet["_nominal"]:
                print_red(
                    f"Missing output parquet #{i} for sample {sample} but pickle file produced"
                )
                if not jdl_file in missing_files:
                    missing_files.append(jdl_file)
                    err_files.append(err_file)

    print(f"{len(missing_files)} files to re-run:")
    for f in missing_files:
        print(f)

    print("\nError files:")
    for f in err_files:
        print(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "--location",
        required=True,
        help="output folder of jobs e.g. /eos/uscms/store/user/lpchbbrun3/cmantill/",
        type=str,
    )
    parser.add_argument(
        "--tag",
        required=True,
        help="tag e.g. 25Jun25_v12",
        type=str,
    )
    parser.add_argument("--year", help="year", type=str)
    run_utils.add_bool_arg(parser, "submit-missing", default=False, help="submit missing files")
    run_utils.add_bool_arg(
        parser,
        "check-running",
        default=False,
        help="check against running jobs as well (running_jobs.txt will be updated automatically)",
    )    
    run_utils.add_bool_arg(
        parser,
        "check-condor-samples",
        default=False,
        help="check against the samples that you have generated submission files for",
    )

    args = parser.parse_args()
    main(args)
