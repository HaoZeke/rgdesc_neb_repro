# Descriptor-space nudged elastic band benchmarks (`rgdesc_neb_repro`)

Reproducibility companion for Riemannian descriptor-space nudged elastic band
(NEB), geometry relaxation, and Gaussian-process descriptor kernel benchmarks
using `rgdesc`, `rgmin`, `rgsaddle`, `rgsafemath`, and `TheochemUI/gpridge`. It provides
a Snakemake workflow, the 386-trajectory `readcon-db` corpus, 28 CSV benchmark
tables, SHA-256 verification inventories, and scripts that rebuild all 17
publication figures and `results/macros.tex`.

- Workflow version: `1.4.0` (see `CITATION.cff` and `.zenodo.json`)
- Licenses: `MIT` for workflow and code; `CC-BY-4.0` for archived benchmark
  data records under `results/`
- Archive: [10.5281/zenodo.25467907](https://doi.org/10.5281/zenodo.25467907) (`rgdesc-neb-repro-v1.4.0.tar.gz`; all versions: [10.5281/zenodo.25381438](https://doi.org/10.5281/zenodo.25381438)); data mirror: [rgoswami/rgdesc-neb-repro](https://huggingface.co/datasets/rgoswami/rgdesc-neb-repro) on Hugging Face

## Quickstart

Use [Pixi](https://pixi.sh/) 0.86 or newer on x86-64 Linux. The lockfile
(`pixi.lock`) fixes Python, Snakemake, and the plotting toolchain. Run all
commands from the repository root (the directory containing `Snakefile`).

### 1. Verify archived records

Before regenerating figures, verify the stored records against `SHA256SUMS`
(regenerating PDFs rewrites timestamps/metadata inside output figures):

```console
sha256sum --quiet -c SHA256SUMS
```

### 2. Rebuild all publication figures and LaTeX macros

```console
pixi run --locked figures
```

Equivalent direct Snakemake invocation:

```console
pixi run --locked snakemake figures --profile profiles/local
```

This runs `scripts/generate_figures.py`, `scripts/generate_advanced_figures.py`,
and `scripts/build_paper_figures_native.sh` against the archived CSV tables and
`results/corpus/readcon.db` without rerunning the cluster searches.

### 3. Fetch pinned data from Hugging Face (`fetch_data.py`)

From a fresh checkout (once `dataset_revision` is populated in
`data-manifest.json` after pre-publication upload):

```console
pixi run fetch
# or directly:
pixi run python scripts/fetch_data.py results
```

`scripts/fetch_data.py` downloads each file at the pinned Hugging Face commit
OID and verifies every SHA-256 digest against `data-manifest.json`.

### 4. Publish benchmark records to Hugging Face (`publish-hf`)

```console
pixi run publish-hf
```

`scripts/publish_data.py` uploads to `rgoswami/rgdesc-neb-repro` and refuses
to upload to a public dataset unless `--public` is given; `--public` makes the
dataset public after the upload. It stages
the dataset card from `docs/HF_DATASET_CARD.md`, uploads the archived records
under `results/`, and records the resulting commit OID in `data-manifest.json`.
Run `python3 scripts/publish_data.py --dry-run` to inspect the staged inventory
locally without contacting Hugging Face.

### 5. Build and verify the deterministic Zenodo tarball (`pack-zenodo`)

```console
pixi run pack-zenodo
# or directly:
python3 scripts/pack_zenodo.py
sha256sum --quiet -c SHA256SUMS
sha256sum --quiet -c dist/rgdesc-neb-repro-v1.4.0.tar.gz.sha256
```

`scripts/pack_zenodo.py` produces:

| Artifact | Description |
| --- | --- |
| `SHA256SUMS` | Tracked SHA-256 list of all 345 archived files under `results/` (paths from repo root). |
| `config/records.sha256` | Identical 345 digests with paths relative to `results/` (matching the HF dataset layout). |
| `dist/rgdesc-neb-repro-v1.4.0.tar.gz` | Deterministic Supplementary Software / Zenodo archive (fixed mtime, excluding `.git`, `.pixi`, `bench/target/`, `__pycache__/`, `dist/`, `.snakemake/`, `slurm-logs/`, `wbo_cache/`, `unit_tests.ok`, `lock.mdb`, and duplicate `figures_native/*.pdf`). |
| `dist/rgdesc-neb-repro-v1.4.0.tar.gz.sha256` | Detached SHA-256 checksum for the tarball. |

### 6. Re-run full benchmark stages (Snakemake / Slurm)

```console
pixi run --locked full-local
# Cluster profiles (set resources inside an allocation):
pixi run bench-terra
pixi run bench-elja
```

The full DAG compiles `bench/` (`rgdesc-neb-bench`) and executes scaling,
pullback conditioning, NEB, OCI-NEB, GFN2-xTB, and MLIP stages. Treat the full
workflow as a cluster job rather than a laptop check.

The DAG also builds what the MLIP stages load, from pinned sources: the rgpot
UMA and Metatomic engines (rgpot pinned in `config/pins.yaml`), one UMA-S-1.1
AOTI package per Baker-24 reaction from the Hugging Face checkpoint, the
PET-MAD v1.5.0 model, and the Baker-24 data (checked against
`config/baker24.sha256`). `mlip_smoke` checks both engines against the eager
models before any stage runs. The UMA checkpoint is gated: the run needs a
Hugging Face token in `~/.cache/huggingface/token` on the cluster, never in
the repository.

On Snellius the whole DAG runs in one genoa allocation:

```console
(module purge; unset LD_LIBRARY_PATH; sbatch profiles/snellius/run.sbatch all)
```

[`docs/running-on-a-new-site.md`](docs/running-on-a-new-site.md) covers the
prerequisites, the site config and profile for a new cluster (Snellius and
Liza are worked examples), the token, and the measured wall time and memory
of each rule.

## Publication figures

All 17 publication PDFs live under `results/figures/`. Sixteen of them also
have SHA-256 provenance sidecars (`*.pdf.provenance.json`) under
`results/figures_native/`.

| # | Figure (`results/figures/`) | Producer (`rgpycrumbs` / script) | Primary inputs | Content |
| --- | --- | --- | --- | --- |
| 1 | `fig_descriptor_scaling.pdf` | `plt-scaling` / `generate_figures.py` | `descriptor_scaling.csv` | O(N) descriptor evaluation and analytic Jacobian scaling overhead. |
| 2 | `fig_pullback_conditioning.pdf` | `plt-conditioning` / `generate_figures.py` | `pullback_conditioning.csv` | Raw vs scale-normalized Tikhonov pullback conditioning across descriptors. |
| 3 | `fig_neb_comparison.pdf` | `plt-neb-costs` / `generate_figures.py` | `neb_comparison.csv` | Paired Cartesian vs Riemannian NEB costs on Morse HCN, LJ7, and Cu(100) EMT. |
| 4 | `fig_gpridge_sparse_soap.pdf` | `plt-sparse` / `generate_figures.py` | `gpridge_sparse_soap.csv` | Sparse active-region SOAP Jacobian scaling and entry sparsity ratios. |
| 5 | `fig_xtb_reactions.pdf` | `plt-neb-costs` / `generate_figures.py` | `xtb_neb.csv` | GFN2-xTB paired NEB force-call costs (aligned and 30 deg rotated). |
| 6 | `fig_xtb_mep_structures.pdf` | `plt-mep` / `generate_figures.py` | `readcon.db` (GFN2-xTB paths) | Force-informed Hermite MEP profiles for HCN and vinyl alcohol. |
| 7 | `fig_xtb_wbo_atlas.pdf` | `plt-atlas` / `generate_figures.py` | `readcon.db` (GFN2-xTB paths) | Vector GFN2-xTB Wiberg bond-order atlas along converged MEPs. |
| 8 | `fig_mlip_baker.pdf` | `plt-neb-costs` / `generate_figures.py` | `mlip_neb.csv` | Paired UMA-S-1.1 and Metatomic PET-MAD v1.5.0 Baker focal-6 sweep. |
| 9 | `fig_mlip_bonding_atlas.pdf` | `plt-atlas` / `generate_advanced_figures.py` | `readcon.db` (UMA-S-1.1 paths) | Vector molecular bonding atlas for Claisen, Diels-Alder, and vinyl alcohol. |
| 10 | `fig_mlip_claisen_strip.pdf` | `generate_advanced_figures.py` | `paths/` (Claisen UMA/PET-MAD) | Force-informed Hermite NEB profile strip for the Claisen rearrangement. |
| 11 | `fig_claisen_landscape.pdf` | `plt-landscape` / `generate_advanced_figures.py` | `readcon.db`, `uma_*_landscape_trace.csv` | 2D gradient-informed Matern reaction-valley PES landscapes (Claisen and Diels-Alder). |
| 12 | `fig_benchmark_profiles.pdf` | `plt-profiles` / `generate_advanced_figures.py` | `neb_comparison.csv`, `xtb_neb.csv`, `mlip_neb.csv`, `mlip_ocineb.csv` | Dolan-More performance profiles and convergence acceptance curves. |
| 13 | `fig_tangent_ablation.pdf` | `plt-ablation` / `generate_advanced_figures.py` | `descriptor_tangent_ablation.csv` | Tangent definition, spring schedule, and DNEB ablation on focal MLIP reactions. |
| 14 | `fig_ocineb_gpridge_ladder.pdf` | `plt-ladder` / `generate_advanced_figures.py` | `mlip_neb.csv`, `mlip_ocineb.csv`, `gpridge_baker_ref.csv`, `gpridge_sparse_soap.csv`, `gpridge_descriptors_all_uma.csv` | Four-tier transition-state search cost ladder from CI-NEB to GPRidge + `rgdesc` SOAP (SE and Matern-5/2). |
| 15 | `fig_rgmin_relax.pdf` | `plt-relax` / `generate_advanced_figures.py` | `rgmin_descriptor_relax.csv` | Geometry relaxation comparison across Euclidean, Lindh, and descriptor-space solvers. |
| 16 | `fig_multisaddle_akmc.pdf` | `plt-multisaddle` / `generate_advanced_figures.py` | `multisaddle_lj7_akmc.csv`, `sylvester_minmode_verify.csv` | LJ7 multi-saddle aKMC mechanism discovery and Sylvester inertia verification. |
| 17 | `fig_spectral_kernel.pdf` | `plt-spectral` / `generate_advanced_figures.py` | `spectral_kernel_bench.csv`, `spectral_kernel_rff.csv`, `rgsafemath_conditioning.csv` | Bochner-Matern spectral pullback kernel accuracy, RFF convergence, and `dd64` conditioning. |

## Archived records summary

- `results/paths/`: 386 canonical `readcon` `.con` trajectories.
- `results/corpus/readcon.db/data.mdb`: packed LMDB `readcon-db` corpus for all
  386 trajectories (gitignored and not archived; the 386 trajectories are
  archived as `.con` files under `results/paths/`, from which
  `scripts/build_paper_figures_native.sh` rebuilds the corpus).
- `results/csv/`: 28 CSV benchmark tables.
- `results/figures/`: 27 publication PDFs.
- `results/figures_native/`: 16 `.provenance.json` sidecars matching the native
  `rgpycrumbs` build.
- `results/checks/`: 5 JSON check and roundtrip verification reports.
- `results/macros.tex`: generated LaTeX macros for manuscript numbers.

## Companion software versions

Recorded with exact pinned release commit SHAs in `data-manifest.json`:

| Package | Repository | Release / Ref |
| --- | --- | --- |
| `rgdesc` | `OmniPotentRPC/rgdesc` | `v0.3.0` (`d134b7a2`); records measured at `cb705547`, the same code before the release metadata |
| `rgmin` | `OmniPotentRPC/rgmin` | `v1.6.0` (`0eb33b5c`); records measured at `6c09e570`, the same code before the release metadata |
| `rgsaddle` | `OmniPotentRPC/rgsaddle` | `v2.0.0` (`da0a2509`); records measured at `fa23b3d5`, the same code before the release metadata |
| `rgsafemath` | `OmniPotentRPC/rgsafemath` | `v0.6.0` (crates.io `rgsafemath-core`, PyPI) |
| `rgconf` | `OmniPotentRPC/rgconf` | `v0.4.0` (crates.io, PyPI) |
| `gpridge` | `TheochemUI/gpridge` | `develop` (`2ec790f7`) |
| `chemparseplot` | `HaoZeke/chemparseplot` | `v1.17.2` (PyPI, DOI `10.5281/zenodo.18529752`) |
| `rgpycrumbs` | `HaoZeke/rgpycrumbs` | `v1.17.1` (PyPI, DOI `10.5281/zenodo.18529798`) |

## Citation

Please cite `CITATION.cff` when using this workflow or its archived records:

```bibtex
@software{goswami2026rgdesc_neb_repro,
  author       = {Goswami, Rohit},
  title        = {Descriptor-space nudged elastic band benchmarks: reproducibility package},
  version      = {1.4.0},
  year         = {2026},
  month        = dec,
  affiliation  = {TurtleTech ehf., Reykjavik, Iceland; Science Institute, University of Iceland, VR-III, 107 Reykjavik, Iceland; SURF B.V., Amsterdam, The Netherlands},
  doi          = {10.5281/zenodo.25467907},
  url          = {https://github.com/HaoZeke/rgdesc_neb_repro}
}
```
