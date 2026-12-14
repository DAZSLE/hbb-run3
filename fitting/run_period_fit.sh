#!/bin/bash
# run_period_fit.sh: fit one period (a single era or a merged pair such as 2022all).
# Puts that period's Z+γ cards (pass-bb, pass-cc, fail) and its Z→μμγ card into one card and fits them together:
#   zgammabb -> r_bb ;  zgammacc and wgammacs -> r_ccs ;  z_norm on Zγ in both regions.
# Needs cmsenv and existing datacards (make_datacards.py, make_zmmcr_datacard.py).
# run_zgamma_chain.sh calls this once per period, then combines the periods.
#
# Usage:
#   bash run_period_fit.sh --year 2024 --tag <TAG> [--model zgcr] [--zmmdir <path>] [--suffix _x] [--extra '<combine options>']
#   --model : Z+γ datacard model name (make_datacards --analysis); default "zgcr" -> zgcrModel_<YEAR>
#   --zmmdir: μμγ card directory; default results_zmmcr_gamma_cards/<TAG>/<YEAR>/datacards/zmmcrModel_<YEAR>
#   --suffix: appended to the output names, to keep several fits of the same cards apart
# Outputs in results/<TAG>/<YEAR>/datacards/<model>_fit<suffix>_<YEAR>/:
#   card_<YEAR>.txt, workspace_<YEAR>.root, fitDiagnostics_<YEAR>.root, higgsCombine_singles_<YEAR>.MultiDimFit.mH120.root
set -e
YEAR=2024
TAG=24Aug07_v15
MODEL=zgcr
ZMMDIR=""
SUFFIX=""
EXTRA=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --year)   YEAR=$2;   shift 2 ;;
    --tag)    TAG=$2;    shift 2 ;;
    --model)  MODEL=$2;  shift 2 ;;
    --zmmdir) ZMMDIR=$2; shift 2 ;;
    --suffix) SUFFIX=$2; shift 2 ;;
    --extra)  EXTRA=$2;  shift 2 ;;
    *) echo "Unknown argument: $1"; exit 1 ;;
  esac
done

FITTING_DIR="$(cd "$(dirname "$0")" && pwd)"
ZGCR_DIR="${FITTING_DIR}/results/${TAG}/${YEAR}/datacards/${MODEL}Model_${YEAR}"
ZMMCR_DIR="${ZMMDIR:-${FITTING_DIR}/results_zmmcr_gamma_cards/${TAG}/${YEAR}/datacards/zmmcrModel_${YEAR}}"
OUTDIR="${FITTING_DIR}/results/${TAG}/${YEAR}/datacards/${MODEL}_fit${SUFFIX}_${YEAR}"

mkdir -p "$OUTDIR"; cd "$OUTDIR"

echo "=== Zgamma passbb/passcc/fail (+ z_norm on zgammabb, zgammacc) ==="
for cat in passbb passcc fail; do
    cp "${ZGCR_DIR}/ptbin0zgcr${cat}${YEAR}.txt" .
    echo "z_norm rateParam * zgammabb 1 [0,5]" >> ptbin0zgcr${cat}${YEAR}.txt
    echo "z_norm rateParam * zgammacc 1 [0,5]" >> ptbin0zgcr${cat}${YEAR}.txt
done
cp "${ZGCR_DIR}/${MODEL}Model_${YEAR}.root" .

echo "=== Z->mumu card (already carries z_norm on zmm) ==="
cp "${ZMMCR_DIR}/ptbin0zmmcrinclusive${YEAR}.txt" .
cp "${ZMMCR_DIR}/zmmcrModel_${YEAR}.root" .

echo "=== combineCards (passbb + passcc + fail + zmm) ==="
combineCards.py \
    ptbin0zgcrpassbb${YEAR}=ptbin0zgcrpassbb${YEAR}.txt \
    ptbin0zgcrpasscc${YEAR}=ptbin0zgcrpasscc${YEAR}.txt \
    ptbin0zgcrfail${YEAR}=ptbin0zgcrfail${YEAR}.txt \
    ptbin0zmmcrinclusive${YEAR}=ptbin0zmmcrinclusive${YEAR}.txt \
    > card${SUFFIX}_${YEAR}.txt

echo "=== workspace (zgammabb -> r_bb; zgammacc + wgammacs -> r_ccs) ==="
text2workspace.py card${SUFFIX}_${YEAR}.txt \
    -P HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel \
    --PO "map=.*/zgammabb:r_bb[1,-100,100]" \
    --PO "map=.*/zgammacc:r_ccs[1,-100,100]" \
    --PO "map=.*/wgammacs:r_ccs[1,-100,100]" \
    -o workspace${SUFFIX}_${YEAR}.root

echo "=== FitDiagnostics (r_bb, r_ccs) ==="
combine -M FitDiagnostics -d workspace${SUFFIX}_${YEAR}.root \
    --redefineSignalPOIs r_bb,r_ccs \
    --saveShapes --saveWithUncertainties \
    --cminDefaultMinimizerStrategy 1 ${EXTRA} \
    -n ${SUFFIX}_${YEAR}

echo "=== MultiDimFit --algo singles (clean profiled errors on r_bb, r_ccs, z_norm) ==="
combine -M MultiDimFit -d workspace${SUFFIX}_${YEAR}.root --algo singles \
    --redefineSignalPOIs r_bb,r_ccs,z_norm \
    --cminDefaultMinimizerStrategy 1 ${EXTRA} \
    -n _singles${SUFFIX}_${YEAR}

echo ""
echo "Done. Results in: $OUTDIR"
