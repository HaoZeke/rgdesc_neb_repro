"""Snakemake DAG for the rgdesc + rgsaddle reproducibility package.

One workflow produces every table, path, figure and macro the paper quotes:

1. ``fetch_upstream`` checks out rgdesc, rgmin, rgsaddle, gpridge and
   rgsafemath at the revisions in ``config/pins.yaml`` under ``upstream/``.
2. ``build_bench`` builds the Rust benchmark harness against those checkouts
   (``[patch.crates-io]`` in ``bench/Cargo.toml``) and records the hashes of
   the descriptor sources it compiled.
3. One ``bench_<stage>`` job per stage writes its CSV tables, ``.con`` paths
   and round-trip checks.
4. ``build_gpridge`` builds ``gprn`` and ``librgsaddle``; the paired Baker-24
   GPRidge benchmark runs as arm x half shards that ``merge_gpridge`` joins
   in the serial order.
5. ``spectral`` and ``dd64`` run the spectral-kernel benchmark and the fp64
   versus double-double Cholesky sweep.
6. ``summarize`` and ``figures`` write the summary, the figures and both macro
   files.

The MLIP engines, the UMA packages, the PET-MAD model and the Baker-24 data
are built and fetched by ``workflow/rules/mlip.smk`` from the pinned rgpot and
gpridge revisions. A site config (``config/site-<host>.yaml``) names only what
is site-specific: the pixi executable and the shell line that puts compilers,
Rust and capnp on PATH. The Slurm resources and job packing per rule come from
the profile, e.g. ``--profile profiles/snellius``.
"""

import glob
import os

from snakemake.exceptions import WorkflowError

configfile: "config/pins.yaml"
configfile: "config/mlip.yaml"

UP = "upstream"
WORK = "work"
BENCH_BIN = "bench/target/release/rgdesc-neb-bench"

localrules: all, fetch, fetch_upstream, summarize, merge_gpridge, pixi_env, cxx_runtime, baker_data, fetch_uma, petmad_model, mlip_reference

include: "workflow/rules/mlip.smk"

# Stages that load the rgpot engines (UMA packages of the focal reactions and
# PET-MAD); xtb needs only the xtb binary of the engine environment.
MLIP_STAGES = {"mlip", "ocineb", "rgmin", "tangent_ablation", "multisaddle", "sota_audit"}

# Outputs each benchmark stage writes (besides results/paths/*.con).
STAGES = {
    "scaling": ["csv/descriptor_scaling.csv", "checks/scaling_meta.json"],
    "pullback": ["csv/pullback_conditioning.csv"],
    "neb": ["csv/neb_comparison.csv", "checks/readcon_roundtrip.json"],
    "gpridge": ["csv/gpridge_sparse_soap.csv"],
    "xtb": ["csv/xtb_neb.csv"],
    "mlip": ["csv/mlip_neb.csv", "checks/mlip_readcon_roundtrip.json"],
    "ocineb": [
        "csv/mlip_ocineb.csv",
        "checks/ocineb_readcon_roundtrip.json",
        "csv/uma_17_claisen_landscape_trace.csv",
        "csv/uma_09_parentdielsalder_landscape_trace.csv",
    ],
    "rgmin": ["csv/rgmin_descriptor_relax.csv"],
    "tangent_ablation": ["csv/descriptor_tangent_ablation.csv"],
    "multisaddle": ["csv/sylvester_minmode_verify.csv", "csv/multisaddle_lj7_akmc.csv"],
    "sota_audit": ["csv/rotation_invariance_sweep.csv", "csv/claisen_irc_verify.csv"],
    # The LJ7 ablation over 32 seeds with the Kabsch displacement control.
    "multisaddle_lj7_seeds": ["csv/multisaddle_lj7_seeds.csv"],
    # Shrinkage weight on the images of the converged MLIP bands.
    "oas_profile": ["csv/oas_profile.csv"],
}
GPR_TABLES = [
    "results/csv/gpridge_descriptors_all_uma.csv",
    "results/csv/gpridge_descriptors_uma.csv",
    "results/csv/gpridge_descriptors_matern52_uma.csv",
]
SPECTRAL_TABLES = [
    "results/csv/spectral_kernel_bench.csv",
    "results/csv/spectral_kernel_rff.csv",
]
FIGURES = [
    "fig_operations",
    "fig_descriptor_scaling",
    "fig_pullback_conditioning",
    "fig_gpridge_sparse_soap",
    "fig_xtb_mep_structures",
    "fig_xtb_wbo_atlas",
    "fig_mlip_bonding_atlas",
    "fig_claisen_landscape",
    "fig_claisen_map",
    "fig_claisen_bonds",
    "fig_dielsalder_map",
    "fig_benchmark_profiles",
    "fig_tangent_ablation",
    "fig_ocineb_gpridge_ladder",
    "fig_rgmin_relax",
    "fig_multisaddle_akmc",
    "fig_spectral_kernel",
]
THEORY_TABLES = [
    "results/csv/metric_theory_critical_points.csv",
    "results/csv/metric_theory_basins.csv",
]
STAGE_OUTPUTS = [f"results/{o}" for outs in STAGES.values() for o in outs]

# GNU time records each stage's peak memory and wall time in its log. Hosts
# without it (Arch ships no /usr/bin/time by default) run the stage bare.
TIMEV = "/usr/bin/time -v" if os.access("/usr/bin/time", os.X_OK) else ""


def stage_env(stage, threads):
    """Exports for one stage: the MLIP runtime where the stage loads it."""
    if stage in MLIP_STAGES or stage == "xtb":
        return mlip_env().format(threads=threads)
    return f"export RAYON_NUM_THREADS=1 OMP_NUM_THREADS={threads} OPENBLAS_NUM_THREADS={threads}"


def stage_inputs(stage):
    if stage in MLIP_STAGES:
        return MLIP_RUNTIME + uma_packages(FOCAL)
    if stage == "xtb":
        return [env_prefix_file("rgpot", ENGINE_ENV)]
    if stage == "oas_profile":
        return ["results/csv/mlip_neb.csv"]
    return []

STATS_FIGURES = [
    "fig_stats_mlip_bands",
    "fig_stats_small_neb",
    "fig_stats_rgmin",
    "fig_stats_tangent",
    "fig_stats_ppc",
    "fig_stats_trace",
]
STATS_TABLES = [
    "results/csv/neb_comparison.csv",
    "results/csv/xtb_neb.csv",
    "results/csv/mlip_neb.csv",
    "results/csv/mlip_ocineb.csv",
    "results/csv/rgmin_descriptor_relax.csv",
    "results/csv/descriptor_tangent_ablation.csv",
    "results/csv/rotation_invariance_sweep.csv",
]


# Figures that a dedicated rule draws.
OWN_RULE_FIGURES = {"fig_spectral_kernel", "fig_operations"}


rule all:
    input:
        STAGE_OUTPUTS,
        GPR_TABLES,
        SPECTRAL_TABLES,
        "results/csv/rgsafemath_conditioning.csv",
        "results/csv/spectral_kernel_cutoff.csv",
        "results/checks/bench_sources.sha256",
        "results/checks/phase1_summary.json",
        expand("results/figures/{f}.pdf", f=FIGURES),
        "results/figures/fig_metric_theory.pdf",
        "results/macros.tex",
        expand("results/figures/{f}.pdf", f=STATS_FIGURES),
        "results/stats_macros.tex",
        "results/derived_macros.tex",
        "results/checks/mlip_smoke.json",
        "results/checks/unit_tests.ok",


rule fetch_upstream:
    output:
        touch(f"{UP}/{{name}}/.pinned"),
    params:
        url=lambda wc: config["upstream"][wc.name]["url"],
        rev=lambda wc: config["upstream"][wc.name]["rev"],
    shell:
        """
        d={UP}/{wildcards.name}
        [ -d "$d/.git" ] || git clone -q {params.url} "$d"
        git -C "$d" fetch -q --tags origin
        # A pin need not sit on a branch head: fetch the commit itself.
        git -C "$d" cat-file -e "{params.rev}^{{commit}}" 2>/dev/null || git -C "$d" fetch -q origin {params.rev}
        git -C "$d" checkout -q --detach {params.rev}
        git -C "$d" log -1 --format='{wildcards.name} %H %s'
        """


rule test_upstream:
    input:
        TOOLCHAIN,
        expand(f"{UP}/{{name}}/.pinned", name=["rgmin", "rgsaddle"]),
    output:
        touch("results/checks/unit_tests.ok"),
    benchmark:
        "results/benchmarks/test_upstream.tsv",
    threads: 8
    params:
        toolchain=lambda wc: toolchain(),
        extra=lambda wc: extra_toolchain("test_upstream"),
    shell:
        """
        {params.toolchain}
        {params.extra}
        export CARGO_BUILD_JOBS={threads}
        (cd {UP}/rgmin && cargo test --release --features descriptor)
        (cd {UP}/rgsaddle && cargo test --release --features descriptor,readcon)
        """


rule bench_lock:
    """Resolve bench/Cargo.lock once against the pinned checkouts (network)."""
    input:
        TOOLCHAIN,
        ancient("bench/Cargo.toml"),
        ancient(expand(f"{UP}/{{name}}/.pinned", name=["rgdesc", "rgmin", "rgsaddle"])),
    output:
        "bench/Cargo.lock",
    benchmark:
        "results/benchmarks/bench_lock.tsv",
    params:
        toolchain=lambda wc: toolchain(),
    shell:
        """
        {params.toolchain}
        cd bench && cargo generate-lockfile && cargo fetch --locked
        """


rule build_bench:
    input:
        TOOLCHAIN,
        "bench/Cargo.toml",
        "bench/Cargo.lock",
        "bench/src/main.rs",
        expand(f"{UP}/{{name}}/.pinned", name=["rgdesc", "rgmin", "rgsaddle"]),
    output:
        bin=BENCH_BIN,
        sources="results/checks/bench_sources.sha256",
    benchmark:
        "results/benchmarks/build_bench.tsv",
    threads: 4
    params:
        toolchain=lambda wc: toolchain(),
    shell:
        """
        {params.toolchain}
        cd bench && CARGO_BUILD_JOBS={threads} cargo build --release --locked --bin rgdesc-neb-bench
        cargo tree -i rgmin --depth 0; cargo tree -i rgsaddle --depth 0; cargo tree -i rgdesc-core --depth 0
        cd ..
        : > {output.sources}
        for f in rgsaddle:src/descriptor_band.rs rgmin:src/precon/descriptor.rs rgmin:src/manifold/descriptor.rs; do
            repo=${{f%%:*}} path=${{f#*:}}
            printf '%s  OmniPotentRPC/%s@%s:%s\\n' "$(sha256sum {UP}/$repo/$path | cut -d' ' -f1)" "$repo" "$(git -C {UP}/$repo rev-parse HEAD)" "$path" >> {output.sources}
        done
        """


for _stage, _outs in STAGES.items():

    rule:
        name:
            f"bench_{_stage}"
        input:
            stage_inputs(_stage),
            bin=BENCH_BIN,
        output:
            [f"results/{o}" for o in _outs],
        log:
            f"results/stage_logs/{_stage}.log",
        benchmark:
            f"results/benchmarks/{_stage}.tsv",
        threads: 1
        params:
            stage=_stage,
            env=lambda wc, threads, _s=_stage: stage_env(_s, threads),
        shell:
            """
            {params.env}
            export TMPDIR="{WORK}/tmp_{params.stage}"; mkdir -p "$TMPDIR"
            {TIMEV} {input.bin} --stage {params.stage} --out results > {log} 2>&1
            grep -E 'Maximum resident|Elapsed' {log} || true
            """


rule build_gpridge:
    input:
        TOOLCHAIN,
        GPRIDGE_TOOLCHAIN,
        f"{UP}/gpridge/.pinned",
    output:
        gprn=f"{UP}/gpridge/build/gprn",
        tests=touch(f"{UP}/gpridge/build/.tests.ok"),
    log:
        "results/stage_logs/build_gpridge.log",
    benchmark:
        "results/benchmarks/build_gpridge.tsv",
    threads: 8
    params:
        toolchain=lambda wc: toolchain(),
        extra=lambda wc: extra_toolchain("build_gpridge"),
    shell:
        """
        {params.toolchain}
        {params.extra}
        export CARGO_BUILD_JOBS={threads}
        cd {UP}/gpridge
        exec > ../../{log} 2>&1
        meson setup --wipe build -Dbuildtype=release -Dwith_drivers=enabled -Dwith_tests=true \
          -Duse_rgmin=enabled -Duse_rgdesc=enabled -Duse_capnp=true -Duse_hdf5=false -Duse_mpi=false \
          -Duse_openblas=false -Dlinalg_backend=eigen \
          "-Dcpp_link_args=-Wl,--allow-multiple-definition"
        for p in rgmin rgsaddle rgdesc rgpot; do echo "$p $(git -C subprojects/$p rev-parse HEAD)"; done
        ninja -C build -j {threads} gprn tests/test_spectral_matern_pullback_kernel tests/test_rgdesc_environment tests/test_atomic_environment_model
        export LD_LIBRARY_PATH="$PWD/build${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
        for d in build/subprojects/* build/subprojects/rgpot/CppCore; do [ -d "$d" ] && LD_LIBRARY_PATH="$PWD/$d:$LD_LIBRARY_PATH"; done
        build/tests/test_spectral_matern_pullback_kernel
        build/tests/test_rgdesc_environment
        GPR_ENVIRONMENT_MATERN52=0 build/tests/test_atomic_environment_model
        GPR_ENVIRONMENT_MATERN52=1 build/tests/test_atomic_environment_model
        """


rule gpridge_shard:
    input:
        MLIP_RUNTIME,
        lambda wc: uma_packages(BAKER_LABELS[12 * int(wc.half):12 * (int(wc.half) + 1)]),
        gprn=f"{UP}/gpridge/build/gprn",
        tests=f"{UP}/gpridge/build/.tests.ok",
        script="scripts/bench_gpridge_descriptors.py",
    output:
        f"{WORK}/gpr_shards/{{arm}}_{{half}}.csv",
    log:
        "results/stage_logs/gpridge_{arm}_{half}.log",
    benchmark:
        "results/benchmarks/gpridge_{arm}_{half}.tsv",
    threads: 2
    params:
        env=lambda wc, threads: mlip_env().format(threads=threads),
    shell:
        """
        {params.env}
        RG=$(ls -1 "$PWD"/{UP}/gpridge/build/librgsaddle.so "$PWD"/{UP}/gpridge/build/subprojects/rgsaddle*/librgsaddle.so 2>/dev/null | head -n 1 || true)
        [ -n "$RG" ] || {{ echo "no librgsaddle.so under {UP}/gpridge/build" >&2; exit 1; }}
        RX=$(python -c "import sys; sys.path.insert(0, 'scripts'); from bench_gpridge_descriptors import DEFAULT_REACTIONS as R; h = int('{wildcards.half}'); print(' '.join(R[12 * h:12 * (h + 1)]))")
        {TIMEV} python -u scripts/bench_gpridge_descriptors.py --gprn "$PWD/{input.gprn}" --rgsaddle-so "$RG" \
          --uma-so "$RGPOT_UMA_SO" --uma-dir "$UMA_BAKER_DIR" --baker-dir "$BAKER_ROOT" --nimages 7 --threads {threads} --timeout 240 \
          --reactions $RX --arms {wildcards.arm} \
          --out-csv {output} --paths-out results/paths --workdir {WORK}/gpr_b24_{wildcards.arm}_{wildcards.half} > {log} 2>&1
        """


rule merge_gpridge:
    input:
        expand(
            f"{WORK}/gpr_shards/{{arm}}_{{half}}.csv",
            arm=config["gpridge_arms"],
            half=config["gpridge_halves"],
        ),
    output:
        GPR_TABLES,
    shell:
        "cd scripts && python merge_gpridge_shards.py ../{WORK}/gpr_shards --csv-dir ../results/csv"


rule spectral:
    input:
        "scripts/bench_spectral_kernel.py",
    output:
        SPECTRAL_TABLES,
        manifest=f"{WORK}/dd64/manifest.tsv",
    benchmark:
        "results/benchmarks/spectral.tsv",
    threads: 4
    shell:
        """
        export OMP_NUM_THREADS={threads}
        rm -rf {WORK}/dd64 && mkdir -p {WORK}/dd64
        cd scripts && python bench_spectral_kernel.py --results ../results --dump-dd64-dir ../{WORK}/dd64
        """


# Pullback and spectral Matern kernels on a pair-cutoff chart that loses
# horizontal rank, where the Cartesian residual has signal to carry.
rule spectral_cutoff:
    input:
        "scripts/bench_spectral_kernel.py",
        SPECTRAL_TABLES,
    output:
        "results/csv/spectral_kernel_cutoff.csv",
        "results/figures/fig_spectral_kernel.pdf",
    benchmark:
        "results/benchmarks/spectral_cutoff.tsv",
    threads: 4
    shell:
        """
        export OMP_NUM_THREADS={threads}
        cd scripts && python bench_spectral_kernel.py --results ../results --cutoff-study
        """


rule dd64:
    input:
        TOOLCHAIN,
        manifest=f"{WORK}/dd64/manifest.tsv",
        rgsafemath=f"{UP}/rgsafemath/.pinned",
        # Only GPRidge's pinned Eigen subproject is compiled against, not gprn.
        gpridge=f"{UP}/gpridge/.pinned",
        src="bench/dd64/rgsafemath_dd64_cond.cpp",
    output:
        "results/csv/rgsafemath_conditioning.csv",
    benchmark:
        "results/benchmarks/dd64.tsv",
    params:
        toolchain=lambda wc: toolchain(),
    shell:
        """
        {params.toolchain}
        (cd {UP}/gpridge && meson subprojects download eigen >/dev/null)
        EIGEN=$(ls -d {UP}/gpridge/subprojects/eigen-3.4.0)
        ${{CXX:-g++}} -O3 -std=c++20 -ffp-contract=off -I{UP}/rgsafemath/include -I"$EIGEN" {input.src} -o {WORK}/dd64/rgsafemath_dd64_cond
        (cd {WORK}/dd64 && ./rgsafemath_dd64_cond manifest.tsv ../../{output})
        """


rule summarize:
    input:
        STAGE_OUTPUTS,
        GPR_TABLES,
    output:
        "results/checks/phase1_summary.json",
    shell:
        "python scripts/summarize_phase1.py --results results"


rule figures:
    input:
        STAGE_OUTPUTS,
        GPR_TABLES,
        SPECTRAL_TABLES,
        "results/csv/rgsafemath_conditioning.csv",
        "results/csv/gpridge_baker_ref.csv",
        "results/checks/phase1_summary.json",
        THEORY_TABLES,
        "results/csv/spectral_kernel_cutoff.csv",
        # derived_macros.py reads the dimer iteration budgets from the harness.
        harness="bench/src/main.rs",
        # A change to a plotting or macro script reruns the rule.
        scripts=[
            "scripts/generate_figures.py",
            "scripts/generate_advanced_figures.py",
            "scripts/derived_macros.py",
            "scripts/figstyle.py",
        ],
    output:
        # Figures drawn by their own rules are left out here; listing one in
        # two rules makes Snakemake delete it before the second rule runs.
        expand("results/figures/{f}.pdf", f=[f for f in FIGURES if f not in OWN_RULE_FIGURES]),
        "results/macros.tex",
        "results/derived_macros.tex",
    benchmark:
        "results/benchmarks/figures.tsv",
    threads: 4
    params:
        eng=env_prefix_file("rgpot", ENGINE_ENV),
    shell:
        """
        xtb="$(cat {params.eng})/bin/xtb"
        export MPLBACKEND=Agg RGPYCRUMBS_NO_CITE=1 CHEMPARSEPLOT_NO_CITE=1
        rm -rf results/corpus/readcon.db
        python scripts/generate_figures.py --results results --xtb "$xtb" --no-stats
        python scripts/generate_advanced_figures.py --results results
        python scripts/derived_macros.py --results results --bench-src {input.harness}
        """


# The metric across operations: endpoint rotation, single-ended search and
# double-ended bands, drawn from the recorded tables alone.
rule operations_figure:
    input:
        "scripts/fig_operations.py",
        "scripts/figstyle.py",
        "results/csv/rotation_invariance_sweep.csv",
        "results/csv/multisaddle_lj7_seeds.csv",
        "results/csv/mlip_neb.csv",
        "results/csv/mlip_ocineb.csv",
    output:
        "results/figures/fig_operations.pdf",
    shell:
        """
        export MPLBACKEND=Agg RGPYCRUMBS_NO_CITE=1 CHEMPARSEPLOT_NO_CITE=1
        python scripts/fig_operations.py --results results
        """


# Proposition 1 on the Mueller--Brown surface: stationary points, Morse
# indices and basins under the Euclidean and the pullback metric.
rule theory_figure:
    input:
        "scripts/fig_metric_theory.py",
        "scripts/figstyle.py",
    output:
        THEORY_TABLES,
        "results/figures/fig_metric_theory.pdf",
    threads: 4
    shell:
        "python scripts/fig_metric_theory.py --results results"



# Bayesian hierarchical models (brms/rstan): effect sizes, success odds and
# diagnostics that replace the paired per-system comparison panels.
rule stats:
    input:
        STATS_TABLES,
        "results/macros.tex",
        scripts=glob.glob("scripts/stats/*.R"),
    output:
        expand("results/figures/{f}.pdf", f=STATS_FIGURES),
        "results/stats/effects.csv",
        "results/stats/diagnostics.csv",
        "results/stats/loo.csv",
        "results/stats_macros.tex",
    threads: 24
    params:
        # R with brms/rstan: from the site (config stats_env) or from PATH.
        env=lambda wc: config.get("stats_env", ":"),
    shell:
        """
        {params.env}
        Rscript scripts/stats/run_all.R . $(( {threads} / 4 > 0 ? {threads} / 4 : 1 ))
        """


rule fetch:
    output:
        touch("results/.fetched"),
    shell:
        "python scripts/fetch_data.py results"
