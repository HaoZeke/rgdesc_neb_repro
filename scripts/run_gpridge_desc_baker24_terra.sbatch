#!/usr/bin/env bash
#SBATCH --job-name=gpridge-desc-b24
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-gpridge-desc-%j.out

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SCRATCH_ROOT="${SCRATCH_ROOT:-${HOME}/var/scratch/gpridge_desc_baker24}"
mkdir -p "${SCRATCH_ROOT}"
python3 -u "${REPO_ROOT}/scripts/bench_gpridge_descriptors.py" \
  --nimages 7 \
  --threads 4 \
  --timeout 240 \
  --arms vanilla_pair rgdesc_soap_resid \
  --out-csv "${REPO_ROOT}/results/csv/gpridge_descriptors_uma.csv" \
  --paths-out "${REPO_ROOT}/results/paths" \
  --workdir "${SCRATCH_ROOT}"
