#!/bin/bash
# Run the workflow on Snellius in one genoa allocation (see
# profiles/snellius/config.yaml for why one allocation).
#
#   sbatch profiles/snellius/run.sbatch [TARGET ...] [SNAKEMAKE OPTIONS]
#
# Submit from the repository root on a scratch file system. A login shell
# with EESSI loaded breaks sbatch (its OpenSSL); submit from a clean
# environment:
#   (module purge; unset LD_LIBRARY_PATH; sbatch profiles/snellius/run.sbatch all)
# Change the slice with sbatch options, e.g. `sbatch -c 96 --mem=168G -t 12:00:00`.
# A run that ends early resumes where it stopped when submitted again. Do not
# start two runs on one checkout at once.
#SBATCH --job-name=rgdescneb
#SBATCH --partition=genoa
#SBATCH --constraint=scratch-node
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=126G
#SBATCH --time=1-00:00:00
#SBATCH --output=results/slurm-logs/run-%j.out
set -euo pipefail
module purge >/dev/null 2>&1 || true
unset LD_LIBRARY_PATH LD_PRELOAD
PIXI="${PIXI:-$HOME/.local/bin/pixi-0.86}"
"$PIXI" install --locked
# One run per checkout: this allocation is the only Snakemake in it, so a
# lock left by a cancelled run (scancel does not let Snakemake clean up) is
# stale and is cleared first.
"$PIXI" run --frozen snakemake --profile profiles/snellius --unlock --cores 1 >/dev/null
# Leave 4 GB of the slice to Snakemake itself and the page cache.
mem_mb=$(( ${SLURM_MEM_PER_NODE:-129024} - 4096 ))
# --resources takes several values, so it goes last, after the targets.
exec "$PIXI" run --frozen snakemake "$@" --profile profiles/snellius \
  --cores "${SLURM_CPUS_PER_TASK:-72}" --resources mem_mb="$mem_mb"
