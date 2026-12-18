#!/bin/bash
#SBATCH --job-name=rgdesc-stats
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --partition=genoa
#SBATCH --output=stats-%j.out
# Fit every Bayesian model, write results/stats/*.csv, the fig_stats_* PDFs and
# results/stats_macros.tex. Submit from the repository root (or set ROOT to a
# copy of it holding results/csv): sbatch scripts/stats/run_stats_snellius.sbatch
set -euo pipefail
module purge
module load 2026 2>/dev/null || true
module load R-bundle-CRAN/2026.07-foss-2026.1
export XALT_EXECUTABLE_TRACKING=no
unset LD_PRELOAD
ROOT=${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$ROOT"
# 6 models in parallel x 4 chains = 24 cores
Rscript scripts/stats/run_all.R "$ROOT" 6
