#!/bin/bash
# inside the activated env: cards + workspace + Asimov significances for setup_sr_$1.json
c=$1; rm -rf matrix/$c; PYTHONPATH=../src python make_datacards.py --year 2024 --tag 26Aug18 --indir matrix/templates --outdir matrix/$c --analysis sr_$c > matrix/$c.log 2>&1; echo "$(date +%T) $c cards rc=$?" >> matrix/status.txt
cd matrix/$c/26Aug18/2024/datacards/sr_${c}_mainModel_2024 || exit 1
bash build.sh > build.log 2>&1; ls workspace.root >/dev/null || exit 1
S=rVBF_bb=1,rggF_bb=1,rVH_bb=1,rVBF_cc=1,rggF_cc=1,rVH_cc=1
for p in rggF_bb rVH_bb rVBF_bb; do o=$(echo $S | tr ',' '\n' | sed 's/=1//' | grep -v "^$p$" | paste -sd,); timeout 900 combine -M Significance -m 125 -t -1 --signif workspace.root --redefineSignalPOI $p --setParameters $S --freezeParameters $o -n _$p > sig_$p.txt 2>&1; echo "$c $p $(grep Significance: sig_$p.txt)" >> /uscms_data/d3/zzhao2/hbb-run3-main/fitting/matrix/status.txt; done
echo "$c DONE" >> /uscms_data/d3/zzhao2/hbb-run3-main/fitting/matrix/status.txt
