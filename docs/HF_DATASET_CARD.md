---
pretty_name: Descriptor-space NEB reproducibility records
license: cc-by-4.0
tags:
- chemistry
- computational-chemistry
- nudged-elastic-band
- structural-descriptors
- gaussian-process
- transition-state
- reproducibility
---

# Descriptor-space NEB reproducibility records (`rgoswami/rgdesc-neb-repro`)

Private pre-publication benchmark archive for the Snakemake reproducibility
package in `HaoZeke/rgdesc_neb_repro` (version `1.1.0`). Every path in this
dataset corresponds to a path under `results/` in the workflow repository.

## Contents

### 286-trajectory `readcon-db` corpus

- `paths/` (286 `.con` trajectory files): converged and reference reaction
  paths spanning Morse/EMT model systems, GFN2-xTB reactions, Baker-24 and
  focal-6 MLIP sweeps (UMA-S-1.1 and Metatomic PET-MAD v1.5.0), OCI-NEB
  handoffs, and GPRidge descriptor kernel runs (vanilla pair, SOAP residual,
  Bochner-Matern-5/2 SOAP residual, and atomic environment variants).
- `corpus/readcon.db/data.mdb`: packed LMDB `readcon-db` corpus indexing all
  286 `.con` trajectories for zero-parse figure reconstruction via
  `rgpycrumbs` and `chemparseplot`.

### CSV benchmark tables (`csv/`, 20 files)

- `descriptor_scaling.csv`: O(N) descriptor evaluation and analytic Jacobian
  timing and finite-difference accuracy across system sizes.
- `pullback_conditioning.csv`: raw vs scale-normalized Tikhonov pullback
  conditioning across descriptor families.
- `neb_comparison.csv`: Cartesian vs Riemannian descriptor-space NEB on model
  potentials (HCN Morse, LJ7 clean/rotated, Cu(100) EMT hop).
- `xtb_neb.csv`: GFN2-xTB NEB comparison (HCN and vinyl alcohol, aligned and
  30 deg rotated).
- `mlip_neb.csv`: UMA-S-1.1 and Metatomic PET-MAD v1.5.0 NEB sweep over the
  focal Baker reactions (aligned and 30 deg rotated).
- `mlip_ocineb.csv`: Cartesian and Riemannian OCI-NEB handoff benchmarks on
  UMA-S-1.1 and Metatomic PET-MAD v1.5.0.
- `gpridge_baker_ref.csv`: GPRidge v1.1.1 reference Baker-24 saddle search
  costs and validation call counts.
- `gpridge_sparse_soap.csv`: active-region sparse SOAP Jacobian timings and
  sparsity ratios.
- `gpridge_descriptors_uma.csv`: paired Baker-24 UMA-S-1.1 comparison of
  vanilla pair and `rgdesc` SOAP residual kernels.
- `gpridge_descriptors_matern52_uma.csv`: Baker-24 UMA-S-1.1 run using the
  Bochner-Matern-5/2 `rgdesc` SOAP residual kernel.
- `gpridge_descriptors_all_uma.csv`: combined Baker-24 UMA-S-1.1 descriptor
  kernel comparison table.
- `rgmin_descriptor_relax.csv`: geometry relaxation comparison (Euclidean
  L-BFGS, Lindh, SOAP/Morse preconditioners, rigid R-LBFGS, SOAP manifold).
- `descriptor_tangent_ablation.csv`: tangent definition, spring schedule, and
  DNEB ablation across focal MLIP reactions.
- `multisaddle_lj7_akmc.csv`: LJ7 multi-saddle aKMC mechanism discovery under
  Cartesian, Riemannian, and deflated launch policies.
- `sylvester_minmode_verify.csv`: Sylvester inertia and minimum-mode
  verification between Euclidean and Riemannian Hessians.
- `spectral_kernel_bench.csv`: spectral Bochner-Matern pullback kernel
  conditioning and LOO energy/force accuracy.
- `spectral_kernel_rff.csv`: random Fourier feature approximation error vs
  feature count for Bochner-Matern kernels.
- `rgsafemath_conditioning.csv`: double-double (`dd64`) vs `f64` Cholesky
  conditioning and residual comparison from `rgsafemath`.
- `uma_09_parentdielsalder_landscape_trace.csv`: optimization trajectory trace
  for the UMA-S-1.1 parent Diels-Alder landscape.
- `uma_17_claisen_landscape_trace.csv`: optimization trajectory trace for the
  UMA-S-1.1 Claisen rearrangement landscape.

### Figures, checks, and macros

- `figures/` (17 PDF files): publication vector figures.
- `figures_native/` (16 `.provenance.json` files): SHA-256 input/output and
  tool-version provenance sidecars (duplicate PDFs matching `figures/` are
  omitted from the archive).
- `checks/` (5 JSON files): `phase1_summary.json`, `scaling_meta.json`,
  `readcon_roundtrip.json`, `mlip_readcon_roundtrip.json`, and
  `ocineb_readcon_roundtrip.json`.
- `macros.tex`: generated LaTeX numerical macros consumed by the manuscript.

## SHA-256 provenance

Every file in this dataset is pinned by SHA-256 digest in three synchronized
inventories inside `HaoZeke/rgdesc_neb_repro`:

1. `SHA256SUMS` (paths rooted at `results/`).
2. `config/records.sha256` (paths relative to `results/`, matching this
   dataset's layout).
3. `data-manifest.json` (JSON list of `{path, bytes, sha256}` verified by
   `scripts/fetch_data.py`).

Transient scheduler logs (`slurm-logs/`), xTB scratch caches (`wbo_cache/`),
Snakemake marker files (`unit_tests.ok`), and LMDB runtime lock files
(`lock.mdb`) are excluded.

## Companion software versions

- `rgdesc`: `v0.1.3` (`OmniPotentRPC/rgdesc`, commit `307791046d2b6538fda88d17a559f7c83314dc1e`)
- `rgmin`: develop after `v1.2.3` (`OmniPotentRPC/rgmin`, commit `ba997ac3361d120cb1d90e99cd88fa7c0cc11289`, DOI `10.5281/zenodo.24437655`)
- `rgsaddle`: develop after `v1.2.3` (`OmniPotentRPC/rgsaddle`, commit `e500c2473c4b763fdf016a97ac4e99b2f3ddb4f0`, DOI `10.5281/zenodo.23652319`)
- `rgsafemath`: `v0.6.0` (`OmniPotentRPC/rgsafemath`, commit `7efea44375480da914993e4f7228bdd5e5f5434b`)
- `rgconf`: `v0.4.0` (`OmniPotentRPC/rgconf`, commit `2d800341862fc7c0c4374119cb1fcf78b217428c`)
- `gpridge`: `v1.2.0` (`TheochemUI/gpridge`, commit `0b1d3552abc0c271a1273d0ecc872d312eb1f69a`)
- `chemparseplot`: `v1.17.2` (`HaoZeke/chemparseplot`, commit `279ab95549f8dda21541b83a321cfe8a4cd88d12`, DOI `10.5281/zenodo.18529752`)
- `rgpycrumbs`: `v1.17.1` (`HaoZeke/rgpycrumbs`, commit `2b1898246ef52b94619cecbed1e903f9a4d986d8`, DOI `10.5281/zenodo.18529798`)

## License

- Benchmark data records (`results/`): Creative Commons Attribution 4.0
  International (`CC-BY-4.0`).
- Workflow, benchmark harness, and plotting scripts (`HaoZeke/rgdesc_neb_repro`):
  MIT License (`MIT`).

## Citation

```bibtex
@software{goswami2026rgdesc_neb_repro,
  author       = {Goswami, Rohit},
  title        = {Descriptor-space nudged elastic band benchmarks: reproducibility package},
  version      = {1.1.0},
  year         = {2026},
  month        = dec,
  affiliation  = {TurtleTech ehf., Reykjavik, Iceland; Science Institute, University of Iceland, VR-III, 107 Reykjavik, Iceland; SURF B.V., Amsterdam, The Netherlands},
  url          = {https://github.com/HaoZeke/rgdesc_neb_repro}
}
```

The Zenodo DOI will be added to `CITATION.cff` once the archive is deposited.
