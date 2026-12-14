#!/bin/bash
# run_zgamma_chain.sh: the full Z+γ / Z→μμγ tagger-calibration chain on LPC, from skims to results.
#
#   1. hists    Z+γ templates (make_hists_dask.py, per era) and μμγ m_μμ templates (make_zmumu_plots.py)
#   2. collect  copy each era's template shelves from EOS, write one ROOT file per era,
#               add up the eras of each fitted period (2022all = 2022 + 2022EE, 2023all = 2023 + 2023BPix)
#   3. cards    Z+γ datacards (make_datacards.py) and μμγ datacards (make_zmmcr_datacard.py) per period
#   4. fit      Z+γ + μμγ fit per period (run_period_fit.sh), then robust singles on r_bb, r_ccs, z_norm
#   5. combine  all periods together (combineCards.py, qcd_norm renamed per period), robust singles,
#               prefit and postfit FitDiagnostics
#   6. impacts  combineTool impacts on r_bb and r_ccs, per period and for the combination
#   7. plots    prefit / postfit plots with combine_postfits, per period and for the combination
#
# The transfer-factor orders come from the setup ("tfmc_order", "tfres_order" and their "_by_period"
# overrides, chosen by the F-test); the photon cut from its "photon_pt_min".
#
# Usage (from fitting/, with a valid grid proxy):
#   bash run_zgamma_chain.sh --tag 27Jan10_reskim --skims /eos/uscms/store/group/lpchbbrun3/skims/26Dec08
#   bash run_zgamma_chain.sh --tag 27Jan10_reskim --skims ... --steps "cards fit combine impacts plots"
#
# Options:
#   --tag TAG        results tag (required); outputs go to results/<TAG>/ and results_zgcr_<TAG>/
#   --skims DIR      skims directory holding one folder per era (/eos/uscms/... path, as make_hists_dask expects)
#   --setup FILE     Z+γ setup in fitting/ (default setup_zgcr_pho220_syst.json)
#   --periods "..."  periods to fit (default "2022all 2023all 2024"); a single era is also a valid period
#   --steps "..."    steps to run (default: all seven, in order)
# Environment (defaults for LPC):
#   CMSSW_DIR      CMSSW area with Combine and CombineHarvester (default ~/nobackup/CMSSW_14_1_0_pre4)
#   HBB_ACTIVATE   shell code that activates the hbb python env (default: micromamba activate hbb)
#   COFFEA_IMAGE   coffea-dask image for make_hists_dask.py (default coffeateam/coffea-dask-almalinux9:2025.12.0-py3.10)
#   POSTFIT_STYLE  optional style file for combine_postfits
#
# Before the histogram step, the EOS folder FITTING_TEMPLATES is moved aside to FITTING_TEMPLATES_before_<TAG>
# (collect would otherwise add the new templates to the old ones). Nothing is deleted.
set -uo pipefail

TAG=""; SKIMS=""; SETUP=setup_zgcr_pho220_syst.json
PERIODS="2022all 2023all 2024"; STEPS="hists collect cards fit combine impacts plots"
while [[ $# -gt 0 ]]; do
    case $1 in
        --tag)     TAG=$2;     shift 2 ;;
        --skims)   SKIMS=$2;   shift 2 ;;
        --setup)   SETUP=$2;   shift 2 ;;
        --periods) PERIODS=$2; shift 2 ;;
        --steps)   STEPS=$2;   shift 2 ;;
        -h|--help) sed -n '2,36p' "$0"; exit 0 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done
[ -n "$TAG" ] || { echo "--tag is required"; exit 1; }

F="$(cd "$(dirname "$0")" && pwd)"; REPO=$(dirname "$F")
CMSSW_DIR=${CMSSW_DIR:-$HOME/nobackup/CMSSW_14_1_0_pre4}
HBB_ACTIVATE=${HBB_ACTIVATE:-'export MAMBA_ROOT_PREFIX=$HOME/nobackup/micromamba; eval "$($HOME/nobackup/.local/bin/micromamba shell hook -s bash)"; micromamba activate hbb'}
COFFEA_IMAGE=${COFFEA_IMAGE:-coffeateam/coffea-dask-almalinux9:2025.12.0-py3.10}
EOS=root://cmseos.fnal.gov; X="xrdfs $EOS"; EOSU=/store/group/lpchbbrun3/$USER
ANA=$(basename "$SETUP" .json); ANA=${ANA#setup_}; MODEL=${ANA}_main
HOUT=results_zgcr_$TAG; ZGT=$F/$HOUT/$TAG            # Z+γ templates per era and period
ZROOT=$F/results_zmmcr_$TAG                         # μμγ templates per era and period
ZCARDS=$F/results_zmmcr_gamma_cards/$TAG            # μμγ datacards
RES=$F/results/$TAG; COMB=$RES/combined; WORK=$F/work_$TAG
SUMMARY=$RES/SUMMARY.txt
export X509_USER_PROXY=${X509_USER_PROXY:-$HOME/x509up_u$(id -u)}
mkdir -p "$RES" "$WORK"

step() { echo; echo "|$(date '+%F %T')| ===== $*"; }
die()  { echo "|$(date '+%F %T')| FATAL: $*"; echo "FAILED at: $*" >> "$SUMMARY"; exit 1; }
want() { [[ " $STEPS " == *" $1 "* ]]; }
hbb()  { bash -c "$HBB_ACTIVATE && export PYTHONPATH=$REPO/src:$F && cd $F && $1"; }
cms()  { bash -c "source /cvmfs/cms.cern.ch/cmsset_default.sh && cd $CMSSW_DIR/src && eval \$(scramv1 runtime -sh) && cd $F && $1"; }
eras_of() { case $1 in 2022all) echo "2022 2022EE" ;; 2023all) echo "2023 2023BPix" ;; *) echo "$1" ;; esac; }
label_of() { case $1 in 2022all) echo "2022+2022EE" ;; 2023all) echo "2023+2023BPix" ;; *) echo "$1" ;; esac; }
lumi_of() { hbb "python -c \"from hbb.common_vars import LUMI; print(round(sum(LUMI[e] for e in '$(eras_of $1)'.split()) / 1000, 1))\""; }
setup_get() { hbb "python -c \"import json; print(json.load(open('$SETUP'))$1)\""; }

[ -f "$F/$SETUP" ] || die "setup $SETUP not found in $F"
ROOTNAME=$(setup_get "['root_filename']")                       # e.g. fitting_{year}_zgcr_regmass_pho220_syst.root
PHO=$(setup_get ".get('photon_pt_min', 120.0)")
JRANGE=$(setup_get ".get('jmsr_nuis_range', 5)")
ALLERAS=$(for p in $PERIODS; do eras_of $p; done | tr ' ' '\n' | awk 'NF && !s[$0]++' | tr '\n' ' ')
zgfile() { echo "$ZGT/${ROOTNAME//\{year\}/$1}"; }
jm() { local r=""; for y in "$@"; do r="$r:CMS_jms_$y=-$JRANGE,$JRANGE:CMS_jmr_$y=-$JRANGE,$JRANGE"; done; echo "${r#:}"; }
ranges() { echo "--setParameterRanges r_bb=-1,5:r_ccs=-1,5:z_norm=0,5:$(jm "$@") --robustFit 1 --cminDefaultMinimizerStrategy 0 --setRobustFitTolerance 5"; }
perioddir() { echo "$RES/$1/datacards/${MODEL}_fit_$1"; }

{ echo "run_zgamma_chain.sh tag $TAG, setup $SETUP (photon pT > $PHO), periods $PERIODS, steps: $STEPS"
  echo "skims: ${SKIMS:-(not used)}; started $(date)"; } > "$SUMMARY"

# ---- 1. histograms -------------------------------------------------------------------------------
if want hists; then
    [ -n "$SKIMS" ] || die "--skims is needed for the hists step"
    voms-proxy-info -file "$X509_USER_PROXY" -exists -valid 4:00 || die "grid proxy (needs > 4 h)"
    if $X stat $EOSU/FITTING_TEMPLATES > /dev/null 2>&1; then
        $X stat $EOSU/FITTING_TEMPLATES_before_$TAG > /dev/null 2>&1 && die "FITTING_TEMPLATES_before_$TAG exists"
        $X mv $EOSU/FITTING_TEMPLATES $EOSU/FITTING_TEMPLATES_before_$TAG || die "moving FITTING_TEMPLATES aside"
        echo "moved the old FITTING_TEMPLATES to FITTING_TEMPLATES_before_$TAG" >> "$SUMMARY"
    fi
    IMG=$(realpath /cvmfs/unpacked.cern.ch/registry.hub.docker.com/$COFFEA_IMAGE)
    export APPTAINER_BINDPATH=/uscmst1b_scratch,/cvmfs,/cvmfs/grid.cern.ch/etc/grid-security:/etc/grid-security,/etc/condor/config.d/01_cmslpc_interactive,/usr/local/bin/cmslpc-local-conf.py:/usr/local/bin/cmslpc-local-conf.py.orig,.cmslpc-local-conf:/usr/local/bin/cmslpc-local-conf.py
    mkdir -p /uscmst1b_scratch/lpc1/3DayLifetime/$USER
    for E in $ALLERAS; do
        step "1. Z+γ templates $E"
        (cd "$REPO" && apptainer exec -B "$REPO":/srv --pwd /srv "$IMG" /bin/bash -c "source /srv/.bashrc && cd fitting &&
            python -u make_hists_dask.py --year $E --setup $SETUP --data-dir $SKIMS/$E --save-templates --outdir $HOUT") \
            > "$WORK/hists_$E.log" 2>&1 || die "make_hists_dask $E (log $WORK/hists_$E.log)"
        step "1. μμγ templates $E"
        mkdir -p "$WORK/zmm_$E" "$ZROOT"   # --xrootd copies parquets to ./local_parquet: run in a scratch folder
        hbb "cd $WORK/zmm_$E && python -u $F/make_zmumu_plots.py --year $E --tag $TAG --data-dir $SKIMS/$E --gamma --save-root \
             --xrootd --photon-pt-cut $PHO --outdir $WORK/zmm_$E/plots --outdir-root $ZROOT && rm -rf local_parquet local_pickle" \
            > "$WORK/zmm_$E.log" 2>&1 || die "make_zmumu_plots $E (log $WORK/zmm_$E.log)"
    done
fi

# ---- 2. collect and merge periods ----------------------------------------------------------------
merge() {  # out srcs...
    local OUT=$1; shift
    hbb "python - $OUT $* <<'PY'
import sys, uproot
out, srcs = sys.argv[1], sys.argv[2:]; tot = {}
for s in srcs:
    with uproot.open(s) as f:
        for k in f.keys(cycle=False):
            h = f[k].to_hist(); tot[k] = h if k not in tot else tot[k] + h
with uproot.recreate(out) as fo:
    for k, h in tot.items(): fo[k] = h
print(f'{out}: {len(tot)} histograms from {len(srcs)} files')
PY"
}
if want collect; then
    step "2. collect"
    mkdir -p "$ZGT"
    for E in $ALLERAS; do
        S=$WORK/shelves/$E; mkdir -p "$S"
        for f in $($X ls $EOSU/FITTING_TEMPLATES | grep "/fitting_${E}_"); do
            xrdcp -s -f $EOS/$f "$S/" || die "xrdcp $f"
        done
        N=$(ls "$S"/*.dat 2> /dev/null | wc -l); echo "$E: $N template shelves" >> "$SUMMARY"
        [ "$N" -gt 0 ] || die "no template shelves for $E"
        hbb "cd $S && python -c \"from pathlib import Path; from template_utils import shelve_to_root; shelve_to_root('$S', Path('$(zgfile $E)'))\"" \
            > "$WORK/collect_$E.log" 2>&1 || die "collect $E"
    done
    for P in $PERIODS; do
        ER=$(eras_of $P)
        [ "$ER" = "$P" ] || merge "$(zgfile $P)" $(for e in $ER; do zgfile $e; done) >> "$SUMMARY" || die "merge Z+γ $P"
        merge "$ZROOT/fitting_${P}_zmmcr_mll.root" $(for e in $ER; do echo "$ZROOT/fitting_${e}_zmmcr_gamma_mll.root"; done) >> "$SUMMARY" \
            || die "merge μμγ $P"
    done
fi

# ---- 3. datacards --------------------------------------------------------------------------------
if want cards; then
    for P in $PERIODS; do
        step "3. datacards $P"
        LOG=$WORK/datacards_$P.log
        hbb "python make_datacards.py --year $P --tag $TAG --analysis $ANA --indir $ZGT" > "$LOG" 2>&1 || {
            echo "$P: QCD MC pre-fit not clean; retrying with --accept-approx-qcdfit" >> "$SUMMARY"
            hbb "python make_datacards.py --year $P --tag $TAG --analysis $ANA --indir $ZGT --accept-approx-qcdfit" > "$LOG" 2>&1 \
                || die "make_datacards $P (log $LOG)"; }
        grep -E "TF order|QCD MC pre-fit|refit" "$LOG" | sort -u | sed "s/^/  $P /" >> "$SUMMARY"
        hbb "python make_zmmcr_datacard.py --year $P --tag $TAG --indir $ZROOT --outdir results_zmmcr_gamma_cards" \
            > "$WORK/zmmcard_$P.log" 2>&1 || die "make_zmmcr_datacard $P"
    done
fi

# ---- 4. per-period fits --------------------------------------------------------------------------
report() {  # dir workspace fitdiagnostics periods...: robust POIs and JMS/JMR into the summary
    local D=$1 WS=$2 FD=$3; shift 3
    cms "cd $D && combine -M MultiDimFit -d $WS --algo singles --redefineSignalPOIs r_bb,r_ccs,z_norm $(ranges "$@") -n _robust > robust.log 2>&1"
    grep -E "^ *(r_bb|r_ccs|z_norm) *:" "$D/robust.log" || echo "  robust fit failed (see $D/robust.log)"
    cms "python3 - $D/$FD <<'PY'
import sys, ROOT
f = ROOT.TFile.Open(sys.argv[1]); r = f.Get('fit_s') if f else None
if not r:
    sys.exit('  fit_s not found in ' + sys.argv[1])
print(f'  fit_s status {r.status()} covQual {r.covQual()}')
for p in sorted(r.floatParsFinal(), key=lambda p: p.GetName()):
    n = p.GetName()
    if n.startswith(('CMS_jms_', 'CMS_jmr_')):
        u = 0.01 if 'jms' in n else 0.10
        print(f'  {n:22s} {p.getVal():+.2f} +- {p.getError():.2f}  ->  {n[4:7].upper()} = {1 + u * p.getVal():.3f} +- {u * p.getError():.3f}')
PY"
}
if want fit; then
    for P in $PERIODS; do
        step "4. fit $P"
        D=$(perioddir $P)
        cms "bash run_period_fit.sh --year $P --tag $TAG --model $MODEL \
             --zmmdir $ZCARDS/$P/datacards/zmmcrModel_$P --extra '--setParameterRanges $(jm $P)'" > "$WORK/fit_$P.log" 2>&1 \
            || echo "$P: run_period_fit.sh returned non-zero (log $WORK/fit_$P.log)" >> "$SUMMARY"
        [ -f "$D/workspace_$P.root" ] || die "no workspace for $P"
        { echo; echo "=== $P ($(label_of $P), $(lumi_of $P) fb-1)"; report "$D" workspace_$P.root fitDiagnostics_$P.root $P; } >> "$SUMMARY" 2>&1
    done
fi

# ---- 5. combination ------------------------------------------------------------------------------
NP=$(echo $PERIODS | wc -w)
if want combine && [ "$NP" -gt 1 ]; then
    step "5. combination of $PERIODS"
    mkdir -p "$COMB"; CARDS=""
    for P in $PERIODS; do
        D=$(perioddir $P); [ -f "$D/card_$P.txt" ] || die "no card for $P"
        cp "$D"/*Model_*.root "$COMB/"
        sed "s/^qcd_norm /qcd_norm_$P /" "$D/card_$P.txt" > "$COMB/card_$P.txt"
        CARDS="$CARDS y$P=card_$P.txt"
    done
    POI="--redefineSignalPOIs r_bb,r_ccs,z_norm $(ranges $PERIODS)"
    cms "cd $COMB && combineCards.py $CARDS > card_all.txt &&
         text2workspace.py card_all.txt -P HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel \
            --PO 'map=.*/zgammabb:r_bb[1,-100,100]' --PO 'map=.*/zgammacc:r_ccs[1,-100,100]' \
            --PO 'map=.*/wgammacs:r_ccs[1,-100,100]' -o workspace_all.root > t2w.log 2>&1" || die "combination workspace"
    # best fit saved as a snapshot; prefit shapes from a separate FitDiagnostics (a snapshot start has prefit = postfit)
    cms "cd $COMB && combine -M MultiDimFit -d workspace_all.root $POI --saveWorkspace -n _snap > snap.log 2>&1;
         combine -M FitDiagnostics -d workspace_all.root --redefineSignalPOIs r_bb,r_ccs,z_norm --skipSBFit --skipBOnlyFit \
            --saveShapes --saveWithUncertainties -n _prefit > fd_prefit.log 2>&1;
         combine -M FitDiagnostics -d higgsCombine_snap.MultiDimFit.mH120.root --snapshotName MultiDimFit $POI --robustHesse 1 \
            --skipBOnlyFit --saveShapes --saveWithUncertainties -n _post > fd_post.log 2>&1 ||
         combine -M FitDiagnostics -d higgsCombine_snap.MultiDimFit.mH120.root --snapshotName MultiDimFit $POI \
            --skipBOnlyFit --saveShapes --saveWithUncertainties -n _post > fd_post_nohesse.log 2>&1"
    [ -f "$COMB/fd_post_nohesse.log" ] && echo "combination: robustHesse failed, the postfit plots have no uncertainty band" >> "$SUMMARY"
    { echo; echo "=== combination $PERIODS (r_bb, r_ccs, z_norm shared; JMS/JMR, QCD, lumi per period)";
      report "$COMB" workspace_all.root fitDiagnostics_post.root $PERIODS; } >> "$SUMMARY" 2>&1
fi

# ---- 6. impacts ----------------------------------------------------------------------------------
impacts() {  # dir workspace periods...: per-nuisance impacts on r_bb and r_ccs (fail-bin qcdparams left out)
    local D=$1 WS=$2; shift 2
    local O="-d $WS -m 125 --redefineSignalPOIs r_bb,r_ccs,z_norm $(ranges "$@")"
    cms "cd $D && combineTool.py -M Impacts $O --doInitialFit > impacts_initial.log 2>&1 &&
         combineTool.py -M Impacts $O --doFits --parallel 8 --exclude 'rgx{qcdparam_.*}' > impacts_fits.log 2>&1 &&
         combineTool.py -M Impacts -d $WS -m 125 --redefineSignalPOIs r_bb,r_ccs,z_norm --exclude 'rgx{qcdparam_.*}' \
            -o impacts.json > impacts_json.log 2>&1 &&
         for p in r_bb r_ccs; do plotImpacts.py -i impacts.json -o impacts_\$p --POI \$p > /dev/null 2>&1; done" || {
        echo "  impacts failed in $D"; return 1; }
    python3 - "$D/impacts.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for poi in ("r_bb", "r_ccs"):
    rows = sorted(((max(abs(p[poi][2] - p[poi][1]), abs(p[poi][1] - p[poi][0])), p["name"]) for p in d["params"] if poi in p), reverse=True)
    print(f"  leading impacts on {poi}: " + ", ".join(f"{n} {v:.3f}" for v, n in rows[:6]))
PY
}
if want impacts; then
    for P in $PERIODS; do
        step "6. impacts $P"; { echo; echo "--- impacts $P"; impacts "$(perioddir $P)" workspace_$P.root $P; } >> "$SUMMARY" 2>&1
    done
    if [ "$NP" -gt 1 ]; then
        step "6. impacts combination"; { echo; echo "--- impacts combination"; impacts "$COMB" workspace_all.root $PERIODS; } >> "$SUMMARY" 2>&1
    fi
fi

# ---- 7. prefit / postfit plots -------------------------------------------------------------------
plots() {  # dir prefit-file postfit-file channel-prefix period
    local D=$1 FPRE=$2 FPOST=$3 PFX=$4 P=$5
    local STY=${POSTFIT_STYLE:+--style $POSTFIT_STYLE} LU; LU=$(lumi_of $P)
    local COMMON="--data --unblind --year '$(label_of $P)' --cmslabel 'Private Work' --lumi $LU --com 13.6 --dpi 100 --noroot $STY"
    for fit in prefit fit_s; do
        local FD=$FPRE; [ $fit = fit_s ] && FD=$FPOST
        hbb "cd $D && combine_postfits -i $FD -o $D/plots_zgcr_$P --fit $fit $COMMON \
                --sigs zgammabb,zgammacc --rmap zgammabb:r_bb,zgammacc:r_ccs --bkgs wgammacs,qcd,other --onto qcd \
                --cats 'passbb:${PFX}ptbin0zgcrpassbb$P;passcc:${PFX}ptbin0zgcrpasscc$P;fail:${PFX}ptbin0zgcrfail$P' \
                --xlabel 'Jet regressed mass (generic) [GeV]' &&
             combine_postfits -i $FD -o $D/plots_zmm_$P --fit $fit $COMMON \
                --sigs zmm --rmap zmm:z_norm --bkgs ttbar,other --cats 'zmm:${PFX}ptbin0zmmcrinclusive$P' --xlabel '\$m_{\mu\mu}\$ [GeV]'" \
            > "$WORK/plots_${P}_${fit}_$(basename $D).log" 2>&1 || echo "  plots $P $fit failed (log in $WORK)" >> "$SUMMARY"
    done
}
if want plots; then
    for P in $PERIODS; do
        step "7. plots $P"; D=$(perioddir $P)
        plots "$D" fitDiagnostics_$P.root fitDiagnostics_$P.root "" $P
    done
    if [ "$NP" -gt 1 ]; then
        for P in $PERIODS; do
            step "7. plots combination, $P channels"
            plots "$COMB" fitDiagnostics_prefit.root fitDiagnostics_post.root "y${P}_" $P
        done
    fi
fi

step "DONE"; echo; echo "finished $(date)" >> "$SUMMARY"; cat "$SUMMARY"
