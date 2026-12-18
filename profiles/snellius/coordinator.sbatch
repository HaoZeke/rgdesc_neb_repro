#!/bin/bash
# Snakemake coordinator for Snellius: one core on the staging partition, which
# has network access for the localrules. Each other rule is submitted by the
# Slurm executor as its own (group) job; see profiles/snellius/config.yaml.
#
#   sbatch profiles/snellius/coordinator.sbatch [TARGET ...] [SNAKEMAKE OPTIONS]
#
# Submit from the repository root on a scratch file system. A login shell
# with EESSI loaded breaks sbatch (its OpenSSL); submit from a clean
# environment:
#   (module purge; unset LD_LIBRARY_PATH; sbatch profiles/snellius/coordinator.sbatch)
#SBATCH --job-name=rgdescneb-coord
#SBATCH --partition=staging
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=4-00:00:00
#SBATCH --output=results/slurm-logs/coordinator-%j.out
set -euo pipefail
module purge >/dev/null 2>&1 || true
unset LD_LIBRARY_PATH LD_PRELOAD
PIXI="${PIXI:-$HOME/.local/bin/pixi-0.86}"
"$PIXI" install --locked
exec "$PIXI" run --frozen snakemake --profile profiles/snellius "$@"
