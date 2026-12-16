#!/usr/bin/env bash
#SBATCH --job-name=gpridge-m52-b24
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-gpridge-m52-%j.out

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SCRATCH_ROOT="${SCRATCH_ROOT:-${HOME}/var/scratch/gpridge_desc_baker24_m52}"
mkdir -p "${SCRATCH_ROOT}"
GPR_BUILD="${GPR_BUILD:-${REPO_ROOT}/../../TheochemUI/gpr_optim/build_rgdesc_gprn}"
export LD_LIBRARY_PATH="${GPR_BUILD}:${GPR_BUILD}/subprojects/rgdesc:${GPR_BUILD}/subprojects/rgmin:${GPR_BUILD}/subprojects/rgpot/CppCore:${HOME}/.pixi/envs/capnproto/lib:${LD_LIBRARY_PATH:-}"
# First verify Matern-5/2 atomic environment unit tests pass (11/11)
GPR_ENVIRONMENT_MATERN52=1 "${GPR_BUILD}/tests/test_atomic_environment_model"
# Run all 24 Baker reactions with Matern-5/2 rgdesc SOAP residuals
python3 -u "${REPO_ROOT}/scripts/bench_gpridge_descriptors.py" \
  --nimages 7 \
  --threads 4 \
  --timeout 240 \
  --arms rgdesc_soap_matern52 \
  --out-csv "${REPO_ROOT}/results/csv/gpridge_descriptors_matern52_uma.csv" \
  --paths-out "${REPO_ROOT}/results/paths" \
  --workdir "${SCRATCH_ROOT}"
