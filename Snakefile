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

Site paths (MLIP engines, xtb, toolchains) come from a site config, e.g.
``--configfile config/site-terra.yaml``; the Slurm resources per rule come
from the profile, e.g. ``--profile profiles/terra``.
"""

import os

from snakemake.exceptions import WorkflowError

configfile: "config/pins.yaml"

UP = "upstream"
WORK = "work"
BENCH_BIN = "bench/target/release/rgdesc-neb-bench"

localrules: all, fetch, fetch_upstream, summarize, merge_gpridge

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
    "fig_descriptor_scaling",
    "fig_pullback_conditioning",
    "fig_neb_comparison",
    "fig_gpridge_sparse_soap",
    "fig_xtb_reactions",
    "fig_xtb_mep_structures",
    "fig_xtb_wbo_atlas",
    "fig_mlip_baker",
    "fig_mlip_bonding_atlas",
    "fig_claisen_landscape",
    "fig_benchmark_profiles",
    "fig_tangent_ablation",
    "fig_ocineb_gpridge_ladder",
    "fig_rgmin_relax",
    "fig_multisaddle_akmc",
    "fig_spectral_kernel",
]
STAGE_OUTPUTS = [f"results/{o}" for outs in STAGES.values() for o in outs]


def site(key):
    """A site path from the site config, or an error naming the key."""
    if key not in config:
        raise WorkflowError(f"site config has no '{key}'; pass --configfile config/site-<host>.yaml")
    return os.path.expanduser(config[key])


def mlip_env():
    """Shell exports for the MLIP engines, xtb and the capnp compiler."""
    prefix, torch = site("mlip_prefix"), site("torch_env")
    sp = f"{torch}/lib/python3.12/site-packages"
    ld = ":".join([
        f"{prefix}/lib", f"{torch}/lib", f"{sp}/torch/lib",
        f"{sp}/metatomic/torch/torch-2.8/lib", f"{sp}/metatensor/torch/torch-2.8/lib",
        f"{sp}/metatensor/core/lib",
    ])
    return (
        f'export RGPOT_UMA_SO="{prefix}/lib/libuma_engine.so" '
        f'RGPOT_METATOMIC_SO="{prefix}/lib/libmetatomic_engine.so" '
        f'RGPOT_CAPNP="$(command -v capnp)" XTB_BIN="{site("xtb_bin")}" '
        f'LD_LIBRARY_PATH="{ld}:${{{{LD_LIBRARY_PATH:-}}}}" '
        "RAYON_NUM_THREADS=1 OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} OPENBLAS_NUM_THREADS={threads}"
    )


rule all:
    input:
        STAGE_OUTPUTS,
        GPR_TABLES,
        SPECTRAL_TABLES,
        "results/csv/rgsafemath_conditioning.csv",
        "results/checks/bench_sources.sha256",
        "results/checks/phase1_summary.json",
        expand("results/figures/{f}.pdf", f=FIGURES),
        "results/macros.tex",
        "results/derived_macros.tex",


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
        git -C "$d" checkout -q --detach {params.rev}
        git -C "$d" log -1 --format='{wildcards.name} %H %s'
        """


rule test_upstream:
    input:
        expand(f"{UP}/{{name}}/.pinned", name=["rgmin", "rgsaddle"]),
    output:
        touch("results/checks/unit_tests.ok"),
    threads: 8
    shell:
        """
        export CARGO_BUILD_JOBS={threads}
        (cd {UP}/rgmin && cargo test --release --features descriptor)
        (cd {UP}/rgsaddle && cargo test --release --features descriptor,readcon)
        """


rule build_bench:
    input:
        "bench/Cargo.toml",
        "bench/Cargo.lock",
        "bench/src/main.rs",
        expand(f"{UP}/{{name}}/.pinned", name=["rgdesc", "rgmin", "rgsaddle"]),
    output:
        bin=BENCH_BIN,
        sources="results/checks/bench_sources.sha256",
    threads: 4
    params:
        env=lambda wc, threads: mlip_env().format(threads=threads),
    shell:
        """
        {params.env}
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
            bin=BENCH_BIN,
        output:
            [f"results/{o}" for o in _outs],
        log:
            f"results/stage_logs/{_stage}.log",
        threads: 1
        params:
            stage=_stage,
            env=lambda wc, threads: mlip_env().format(threads=threads),
        shell:
            """
            {params.env}
            export TMPDIR="{WORK}/tmp_{params.stage}"; mkdir -p "$TMPDIR"
            /usr/bin/time -v {input.bin} --stage {params.stage} --out results > {log} 2>&1
            grep -E 'Maximum resident|Elapsed' {log}
            """


rule build_gpridge:
    input:
        f"{UP}/gpridge/.pinned",
    output:
        gprn=f"{UP}/gpridge/build/gprn",
        tests=touch(f"{UP}/gpridge/build/.tests.ok"),
    threads: 2
    params:
        mm=lambda wc: site("gpridge_conda_prefix"),
        cp=lambda wc: site("capnproto_prefix"),
    shell:
        """
        export PATH="{params.cp}/bin:{params.mm}/bin:$PATH" CARGO_BUILD_JOBS={threads}
        export PKG_CONFIG_PATH="{params.cp}/lib/pkgconfig:{params.cp}/share/pkgconfig:{params.mm}/lib/pkgconfig${{PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}}"
        cd {UP}/gpridge
        meson setup --wipe build -Dbuildtype=release -Dwith_drivers=enabled -Dwith_tests=true \
          -Duse_rgmin=enabled -Duse_rgdesc=enabled -Duse_capnp=true -Duse_hdf5=false -Duse_mpi=false \
          -Duse_openblas=false -Dlinalg_backend=eigen \
          "-Dcpp_link_args=-Wl,--allow-multiple-definition -L{params.mm}/lib -Wl,-rpath,{params.mm}/lib -L{params.cp}/lib -Wl,-rpath,{params.cp}/lib"
        for p in rgmin rgsaddle rgdesc; do echo "$p $(git -C subprojects/$p rev-parse HEAD)"; done
        ninja -C build -j {threads} gprn tests/test_spectral_matern_pullback_kernel tests/test_rgdesc_environment tests/test_atomic_environment_model
        export LD_LIBRARY_PATH="$PWD/build:{params.cp}/lib:{params.mm}/lib"
        for d in build/subprojects/* build/subprojects/rgpot/CppCore; do [ -d "$d" ] && LD_LIBRARY_PATH="$PWD/$d:$LD_LIBRARY_PATH"; done
        build/tests/test_spectral_matern_pullback_kernel
        build/tests/test_rgdesc_environment
        GPR_ENVIRONMENT_MATERN52=0 build/tests/test_atomic_environment_model
        GPR_ENVIRONMENT_MATERN52=1 build/tests/test_atomic_environment_model
        """


rule gpridge_shard:
    input:
        gprn=f"{UP}/gpridge/build/gprn",
        tests=f"{UP}/gpridge/build/.tests.ok",
        script="scripts/bench_gpridge_descriptors.py",
    output:
        f"{WORK}/gpr_shards/{{arm}}_{{half}}.csv",
    log:
        "results/stage_logs/gpridge_{arm}_{half}.log",
    threads: 2
    params:
        env=lambda wc, threads: mlip_env().format(threads=threads),
    shell:
        """
        {params.env}
        RG=$(ls -1 {UP}/gpridge/build/librgsaddle.so {UP}/gpridge/build/subprojects/rgsaddle*/librgsaddle.so 2>/dev/null | head -n 1 || true)
        [ -n "$RG" ] || {{ echo "no librgsaddle.so under {UP}/gpridge/build" >&2; exit 1; }}
        RX=$(python -c "import sys; sys.path.insert(0, 'scripts'); from bench_gpridge_descriptors import DEFAULT_REACTIONS as R; h = int('{wildcards.half}'); print(' '.join(R[12 * h:12 * (h + 1)]))")
        /usr/bin/time -v python -u scripts/bench_gpridge_descriptors.py --gprn {input.gprn} --rgsaddle-so "$RG" \
          --uma-so "$RGPOT_UMA_SO" --nimages 7 --threads {threads} --timeout 240 \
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
    threads: 4
    shell:
        """
        export OMP_NUM_THREADS={threads}
        rm -rf {WORK}/dd64 && mkdir -p {WORK}/dd64
        cd scripts && python bench_spectral_kernel.py --results ../results --dump-dd64-dir ../{WORK}/dd64
        """


rule dd64:
    input:
        manifest=f"{WORK}/dd64/manifest.tsv",
        rgsafemath=f"{UP}/rgsafemath/.pinned",
        gpridge=f"{UP}/gpridge/build/gprn",
        src="bench/dd64/rgsafemath_dd64_cond.cpp",
    output:
        "results/csv/rgsafemath_conditioning.csv",
    shell:
        """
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
    output:
        expand("results/figures/{f}.pdf", f=FIGURES),
        "results/macros.tex",
        "results/derived_macros.tex",
    threads: 4
    params:
        xtb=lambda wc: site("xtb_bin"),
    shell:
        """
        export MPLBACKEND=Agg RGPYCRUMBS_NO_CITE=1 CHEMPARSEPLOT_NO_CITE=1
        rm -rf results/corpus/readcon.db
        python scripts/generate_figures.py --results results --xtb {params.xtb}
        python scripts/generate_advanced_figures.py --results results
        python scripts/derived_macros.py --results results
        """


rule fetch:
    output:
        touch("results/.fetched"),
    shell:
        "python scripts/fetch_data.py results"
