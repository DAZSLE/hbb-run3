#!/bin/bash
# Histograms + collect for one config on the 26Aug18 skims (DAZSLE main), from the study/pt350-on-main worktree.
# Usage: run_aug18_hists.sh <cfg>   e.g. bin350_fail04_rho2_pt2  (setup file: setup_sr_<cfg>.json)
cd /uscms_data/d3/zzhao2/hbb-run3-main
IMG=coffeateam/coffea-dask-almalinux9:2025.1.1-py3.10
c=$1; t=main_aug18_$c
./run_in_lpcjq.sh $IMG "cd fitting && python -u make_hists_dask.py --year 2024 --tag 26Aug18 --setup setup_sr_$c.json --eos-tag $t --outdir results_$t --save-templates --save-plotting-pkl" > fitting/log_$t.txt 2>&1
./run_in_lpcjq.sh $IMG "cd fitting && python -u collect_hists.py --year 2024 --tag 26Aug18 --eos-tag $t --outdir results_$t --save-templates --save-plotting-pkl" > fitting/log_${t}_collect.txt 2>&1
