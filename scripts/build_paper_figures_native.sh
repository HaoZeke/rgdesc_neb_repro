#!/usr/bin/env bash
# Reproducible publication figure build using native readcon-db + chemparseplot + rgpycrumbs.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -n "${CHEMPARSEPLOT_DIR:-}" && -n "${RGPYCRUMBS_DIR:-}" ]]; then
  export PYTHONPATH="${CHEMPARSEPLOT_DIR}:${RGPYCRUMBS_DIR}${PYTHONPATH:+:$PYTHONPATH}"
fi
export RGPYCRUMBS_NO_CITE=1
export CHEMPARSEPLOT_NO_CITE=1

OUT="${1:-results/figures_native}"
DB="results/corpus/readcon.db"
mkdir -p "$OUT" results/corpus

run_desc() {
  echo ">>> rgpycrumbs descriptor $*"
  pixi run python -m rgpycrumbs.cli --dev --no-cite descriptor "$@"
}

if [[ ! -f "$DB/data.mdb" ]]; then
  run_desc pack-corpus results/paths -o "$DB"
fi

run_desc plt-scaling results/csv/descriptor_scaling.csv -o "$OUT/fig_descriptor_scaling.pdf"
run_desc plt-conditioning results/csv/pullback_conditioning.csv -o "$OUT/fig_pullback_conditioning.pdf"

run_desc plt-neb-costs results/csv/neb_comparison.csv -o "$OUT/fig_neb_comparison.pdf" \
  --system "hcn=HCN → HNC (Morse)" \
  --system "lj7_clean=LJ7 clean" \
  --system "lj7_rot15=LJ7 rot 15°" \
  --system "lj7_rot45=LJ7 rot 45°" \
  --system "cu100_hop=Cu(100) hop (EMT)"

run_desc plt-neb-costs results/csv/xtb_neb.csv -o "$OUT/fig_xtb_reactions.pdf" \
  --system "xtb_hcn=HCN → HNC (xTB)" \
  --system "xtb_hcn_rot30=HCN rot 30° (xTB)" \
  --system "xtb_vinyl_alcohol=Vinyl alc. → acetald. (xTB)" \
  --system "xtb_vinyl_alcohol_rot30=Vinyl alc. rot 30° (xTB)"

run_desc plt-neb-costs results/csv/mlip_neb.csv -o "$OUT/fig_mlip_baker.pdf" \
  --system "uma_01_hcn=HCN (UMA)" \
  --system "uma_01_hcn_rot30=HCN rot 30° (UMA)" \
  --system "uma_03_h2co=H2CO (UMA)" \
  --system "uma_03_h2co_rot30=H2CO rot 30° (UMA)" \
  --system "uma_09_parentdielsalder=Diels–Alder (UMA)" \
  --system "uma_14_vinyl_alcohol=Vinyl alc. (UMA)" \
  --system "uma_17_claisen=Claisen (UMA)" \
  --system "uma_19_hnccs=HNCCS (UMA)" \
  --system "metatomic_09_parentdielsalder=Diels–Alder (PET-MAD)" \
  --system "metatomic_17_claisen=Claisen (PET-MAD)"

run_desc plt-mep "$DB" -o "$OUT/fig_xtb_mep_structures.pdf" \
  --panel "xtb_hcn_soap_lbfgs_arc:xtb_hcn_cartesian_cineb_arc:HCN → HNC (GFN2-xTB)" \
  --panel "xtb_vinyl_alcohol_soap_lbfgs_linear:xtb_vinyl_alcohol_cartesian_cineb_linear:Vinyl alcohol → acetaldehyde (GFN2-xTB)"

run_desc plt-atlas "$DB" -o "$OUT/fig_xtb_wbo_atlas.pdf" \
  --band "xtb_hcn_soap_lbfgs_arc:HCN → HNC (GFN2-xTB)" \
  --band "xtb_vinyl_alcohol_soap_lbfgs_linear:Vinyl alcohol → acetaldehyde (GFN2-xTB)"

run_desc plt-atlas "$DB" -o "$OUT/fig_mlip_bonding_atlas.pdf" \
  --band "uma_17_claisen_soap_lbfgs_idpp:Claisen [3,3] (UMA-S-1.1)" \
  --band "uma_09_parentdielsalder_soap_lbfgs_idpp:Diels–Alder [4+2] (UMA-S-1.1)" \
  --band "uma_14_vinyl_alcohol_soap_lbfgs_idpp:Vinyl alcohol (UMA-S-1.1)"

run_desc plt-landscape "$DB" -o "$OUT/fig_claisen_landscape.pdf" \
  --panel "uma_17_claisen_soap_lbfgs_idpp:uma_17_claisen_cartesian_cineb_idpp:uma_17_claisen_riemannian_soap_ocineb_idpp:Claisen [3,3] (UMA-S-1.1)" \
  --panel "uma_09_parentdielsalder_soap_lbfgs_idpp:uma_09_parentdielsalder_cartesian_cineb_idpp:uma_09_parentdielsalder_riemannian_soap_ocineb_idpp:Diels–Alder [4+2] (UMA-S-1.1)"

run_desc plt-profiles \
  results/csv/neb_comparison.csv \
  results/csv/xtb_neb.csv \
  results/csv/mlip_neb.csv \
  results/csv/mlip_ocineb.csv \
  -o "$OUT/fig_benchmark_profiles.pdf"

run_desc plt-ablation results/csv/descriptor_tangent_ablation.csv -o "$OUT/fig_tangent_ablation.pdf"
run_desc plt-sparse results/csv/gpridge_sparse_soap.csv -o "$OUT/fig_gpridge_sparse_soap.pdf"
run_desc plt-ladder \
  results/csv/mlip_neb.csv \
  results/csv/mlip_ocineb.csv \
  results/csv/gpridge_baker_ref.csv \
  results/csv/gpridge_sparse_soap.csv \
  --descriptors-csv results/csv/gpridge_descriptors_all_uma.csv \
  -o "$OUT/fig_ocineb_gpridge_ladder.pdf"
run_desc plt-relax results/csv/rgmin_descriptor_relax.csv -o "$OUT/fig_rgmin_relax.pdf"
run_desc plt-multisaddle \
  results/csv/multisaddle_lj7_akmc.csv \
  results/csv/sylvester_minmode_verify.csv \
  -o "$OUT/fig_multisaddle_akmc.pdf"
run_desc plt-spectral \
  results/csv/spectral_kernel_bench.csv \
  results/csv/spectral_kernel_rff.csv \
  --safemath results/csv/rgsafemath_conditioning.csv \
  -o "$OUT/fig_spectral_kernel.pdf"

echo "Generated $(ls "$OUT"/*.pdf | wc -l) publication PDFs in $OUT"
