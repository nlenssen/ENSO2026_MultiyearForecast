#!/bin/bash
# Submits the chain as PBS jobs on casper, each step after the ones it needs.
# Usage: PBS_ACCOUNT=<project code> bash jobs/submit_all.sh
# With CONDA_ENV set (name or folder of a conda environment) the jobs run in it instead of npl.
# (Steps s00-s13: the whole chain from the pinned inputs to the two figures and their numbers.)
set -euo pipefail
: "${PBS_ACCOUNT:?set PBS_ACCOUNT to the project code the jobs are charged to}"
cd "$(dirname "$0")/.."
mkdir -p jobs/logs
sub() {    # sub NAME NCPUS MEM WALLTIME DEPEND COMMAND -> job id
    local dep=()
    [ -n "$5" ] && dep=(-W "depend=afterok:$5")
    qsub -A "$PBS_ACCOUNT" -N "$1" -l "select=1:ncpus=$2:mem=$3" -l "walltime=$4" -o jobs/logs/ "${dep[@]}" -v "TAG=$1,CONDA_ENV=${CONDA_ENV:-npl},CMD=$6" jobs/run.pbs
}
s00=$(sub s00 16 20GB 01:00:00 "" "python steps/s00_check_inputs.py")
s01=$(sub s01 1 24GB 01:00:00 "$s00" "python steps/s01_oras5.py && python steps/s02_observations.py")
s03=$(sub s03 8 60GB 01:00:00 "$s00" "python steps/s03_libraries.py")
s04=$(sub s04 1 16GB 01:00:00 "$s01:$s03" "python steps/s04_ma_forecasts.py && python steps/s05_model_starts.py")
s06=$(sub s06 1 60GB 01:00:00 "$s03" "python steps/s06_cross_model_analogs.py")
s07=$(sub s07 8 24GB 00:45:00 "$s01" "python steps/s07_cslim_observed.py")
s08=$(sub s08 8 80GB 01:00:00 "$s03" "python steps/s08_cslim_models.py")
s09=$(sub s09 8 100GB 01:00:00 "$s01:$s03" "python steps/s09_xro_indices.py")
s10=$(sub s10 1 16GB 01:00:00 "$s09" "python steps/s10_xro_forecasts.py forecast hindcasts")
s10x=$(sub s10x 33 100GB 01:30:00 "$s09" "python steps/s10_xro_forecasts.py cross")
s11=$(sub s11 1 16GB 00:30:00 "$s06:$s08:$s10x" "python steps/s11_cross_model_scores.py")
s13=$(sub s13 1 16GB 00:20:00 "$s04:$s07:$s10:$s11" "python steps/s12_figure_inputs.py && python steps/s13_figures.py")
echo "s00 $s00; s01+s02 $s01; s03 $s03; s04+s05 $s04; s06 $s06; s07 $s07; s08 $s08; s09 $s09; s10 $s10; s10 cross $s10x; s11 $s11; s12+s13 $s13"
