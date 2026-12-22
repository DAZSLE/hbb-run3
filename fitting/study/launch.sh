#!/bin/bash
# launch.sh <config> ... : load the combine105 environment without the micromamba lock, run up to 4 configs in parallel
cd /uscms_data/d3/zzhao2/hbb-run3-main/fitting
export MAMBA_ROOT_PREFIX=/uscms_data/d3/zzhao2/micromamba
eval "$(/uscms_data/d3/zzhao2/micromamba/bin/micromamba shell activate -s bash -p /uscms_data/d3/zzhao2/micromamba/envs/combine105 2>/dev/null)"
printf '%s\n' "$@" | xargs -P 4 -L 1 matrix/one.sh
