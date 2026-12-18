# Running the workflow on a new site

The Snakemake DAG builds everything the benchmark stages need from pinned
sources: the upstream libraries (`config/pins.yaml`), the `rgdesc-neb-bench`
harness, GPRidge, the rgpot UMA and Metatomic engines, one UMA AOTI package
per Baker-24 reaction, the PET-MAD model and the Baker-24 data. No rule reads
a prebuilt path from one machine. A site supplies three things:

1. a toolchain line (compilers, Rust, Cap'n Proto, meson, ninja);
2. a pixi binary;
3. a Snakemake profile that says how jobs reach the cluster.

This page walks through those for a new cluster, with Snellius (SURF) as the
worked example, and lists what each rule costs there.

## What the DAG builds and where it comes from

| Piece | Rule | Source | Environment |
| --- | --- | --- | --- |
| rgmin, rgsaddle, rgdesc, gpridge, rgsafemath, rgpot checkouts | `fetch_upstream` | `config/pins.yaml` (commit SHAs) | git |
| Site modules EESSI lacks (Cap'n Proto; a shared-only zstd for GPRidge; cbindgen 0.29.4) | `site_toolchain` | `config/easyconfigs/*.eb`; crates.io | eb-local (stackhands) on EESSI; `cargo install --locked` |
| Upstream unit tests | `test_upstream` | pinned checkouts | site toolchain |
| `bench/Cargo.lock`, bench harness | `bench_lock`, `build_bench` | `bench/` | site toolchain |
| GPRidge `gprn`, `librgsaddle` | `build_gpridge` | pinned gpridge | site toolchain |
| torch, metatomic, fairchem, upet | `pixi_env` | the pinned rgpot and gpridge `pixi.lock` | pixi |
| `libuma_engine.so`, `libmetatomic_engine.so` | `build_mlip_engines` | pinned rgpot | rgpot `umaenginebld` |
| UMA checkpoint (`facebook/UMA`, `uma-s-1p1`) | `fetch_uma` | Hugging Face (gated) | rgpot `umaexport` |
| UMA AOTI packages, one per reaction | `uma_package` | checkpoint + reference saddle | rgpot `umaexport` |
| PET-MAD v1.5.0 (s) TorchScript model | `petmad_model` | upet | gpridge `petmad-assets` |
| Baker-24 endpoints and saddles | `baker_data` | pinned gpridge `bench_data/baker`, checked against `config/baker24.sha256` | none |
| Engine check against the eager models | `mlip_reference`, `mlip_smoke` | one Baker endpoint | both |

Why two routes for software: anything compiled against the site's MPI-free
system stack (Rust, C++ libraries, the bench harness, GPRidge) uses EESSI
plus eb-local, so binaries carry RPATHs into `/cvmfs` and the user's
EESSI-extend prefix and run in later jobs with no modules loaded. torch and
everything that links it come from pixi, because the pinned rgpot and gpridge
revisions lock exact torch, metatomic and fairchem builds, and the engines
must be built against the same torch they run with. EESSI 2026.06 has no
torch at the versions those locks name.

Two torch versions are in play, as rgpot documents: the engines build and run
in `umaenginebld` (torch 2.10), and the UMA packages are traced in
`umaexport` (torch 2.13, fairchem-core 2.23). `mlip_smoke` loads a package
traced in one through an engine built in the other and checks energy and
forces against the eager model, so a version mismatch that matters fails
there rather than in a benchmark stage.

## Prerequisites

- **Slurm** and a scratch file system for the checkout (`results/` and
  `work/` grow to tens of GB; pixi environments add about 15 GB).
- **EESSI** mounted at `/cvmfs/software.eessi.io` (2026.06), or another way
  to put GCC 15, Rust 1.95, meson, ninja and pkgconf on `PATH`.
- **eb-local** (stackhands) on `PATH` if the site uses EESSI and lacks Cap'n
  Proto. It installs into the EESSI-extend prefix (`~/eessi`), one tree per
  CPU target, and builds only on node-local disk inside a job; a site file
  names that disk (`profiles/snellius/eb-local.toml` for Snellius).
- **pixi 0.86 or newer**. The pinned lockfiles do not load in older pixi.
- **Network from compute nodes** to GitHub, PyPI, conda-forge and Hugging
  Face for the localrules. Where only a login or transfer node has network,
  run the localrules there first:
  `snakemake fetch_upstream pixi_env fetch_uma petmad_model baker_data --cores 1`.
- **A Hugging Face token** with access to `facebook/UMA` (gated; request
  access on the model page).

### Hugging Face token

`fetch_uma` reads the token the way `huggingface_hub` does: from
`~/.cache/huggingface/token` or `HF_TOKEN`. Put it in the file on the cluster
and nowhere else:

```console
install -m 600 /dev/null ~/.cache/huggingface/token
# then write the token into it with an editor, not with echo on a command line
```

Never put the token in `config/`, a profile, an sbatch line or a rule
command: those are committed or logged. After `fetch_uma` the checkpoint sits
in the Hugging Face cache, and every later rule runs with
`HF_HUB_OFFLINE=1`. `work/mlip/uma/checkpoint.json` records the repository,
revision, file and sha256 of the checkpoint used, without the token.

## Writing a site config

`config/site-<site>.yaml` holds what is specific to the site and nothing
else:

```yaml
pixi: ~/.local/bin/pixi            # pixi binary, if not the one on PATH
eb_local_bin: ~/.local/bin/eb-local
eb_local_config: profiles/<site>/eb-local.toml   # node-local build space
eb_local:                          # modules EESSI lacks; paths are recipes in this repo
  - config/easyconfigs/CapnProto-1.4.0-GCCcore-15.2.0.eb
toolchain: >-                      # one shell line, run before each build rule
  set +u;
  eval "$("$HOME/.local/bin/eb-local" dev Rust/1.95.0-GCCcore-15.2.0
  CapnProto/1.4.0-GCCcore-15.2.0 Meson/1.10.2-GCCcore-15.2.0
  Ninja/1.13.2-GCCcore-15.2.0 pkgconf/2.5.1-GCCcore-15.2.0)";
  set -u
```

`eb-local dev` prints the module loads plus EasyBuild's RPATH compiler
wrappers; `set +u` is there because EESSI's init is not clean under `set -u`,
which Snakemake shells set. A site without EESSI can put any equivalent on
`PATH` in `toolchain` (see `config/site-terra.yaml`, which uses a conda
prefix). Write `eb-local.toml` with
`eb-local site show slurm --set node_local_root=<node-local root> --set shared_scratch=<scratch>`.

## Writing a profile

Two shapes, chosen by how the site charges:

- **Per-core charging with a minimum per job** (Snellius genoa: at least 24
  cores per job). Run the whole DAG inside one allocation with the local
  executor: `profiles/snellius/run.sbatch` asks for 72 cores and 126 GB (three 24-core charging units at 1.75 GB a core) of a
  genoa node with node-local scratch and runs
  `snakemake --profile profiles/snellius --cores $SLURM_CPUS_PER_TASK --resources mem_mb=...`.
  The profile's `set-threads` and `set-resources` decide how many rules run
  side by side. Group jobs of the Slurm executor are not a substitute:
  snakemake-executor-plugin-slurm 2.8 runs a group's members one at a time
  inside the allocation.
- **Whole idle nodes or no per-job minimum** (Liza `tutti`). One Slurm job
  per rule with `executor: slurm` (`profiles/liza/config.yaml`), with the
  coordinator on a login node or in a one-core job.

Either way, every rule that traces or loads a UMA package must run on one CPU
type: AOTI compiles a package for the ISA of the host that traced it. The
Snellius profile keeps everything on genoa (zen4); the Liza profile pins an
`avx512` constraint.

## Running on Snellius

From a checkout on `/scratch-shared`:

```console
# once: the token, pixi 0.86 at ~/.local/bin/pixi-0.86, eb-local at ~/.local/bin/eb-local
(module purge; unset LD_LIBRARY_PATH; sbatch profiles/snellius/run.sbatch test_upstream mlip_smoke)
(module purge; unset LD_LIBRARY_PATH; sbatch profiles/snellius/run.sbatch all)
```

The login shell's EESSI breaks `sbatch` (OpenSSL), hence the subshell. A run
that stops (time limit, failure, `scancel`) resumes when resubmitted; the
script clears the lock a cancelled run leaves, so never start two runs on one
checkout at once.
Logs: `results/slurm-logs/run-<jobid>.out` for Snakemake, `results/stage_logs/`
per rule, `results/benchmarks/<rule>.tsv` for each rule's wall time and peak
memory.

## Cost per rule on Snellius

MEASUREMENTS

## Checks

- `test_upstream`: the pinned libraries' own test suites.
- `mlip_smoke` (`results/checks/mlip_smoke.json`): loads both engines through
  the C ABI the bench harness uses, evaluates the `01_hcn` reactant, and
  compares energy (1e-3 eV) and forces (5e-3 eV/A, max abs) with the eager
  model from `config/mlip_smoke_reference.json`. That file is the output of
  `mlip_reference` from a run on Snellius; delete it to have the next run
  compute a fresh reference, and store the new one after a pin or model
  change.
