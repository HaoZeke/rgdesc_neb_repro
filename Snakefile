"""Snakemake DAG for the rgdesc + rgsaddle reproducibility package.

Everything — unit-test verification of patched `rgdesc`/`rgsaddle`, building
the benchmark binary, executing scaling/pullback/NEB/gpridge/GFN2-xTB stages
on Slurm compute nodes (`--profile profiles/elja` or `profiles/terra`),
writing canonical `readcon` `.con` paths, generating `chemparseplot` /
`rgpycrumbs` vector PDFs + LaTeX macros, and archiving to private Hugging Face
— runs exclusively through Snakemake.
"""

import glob

localrules: all, fetch, figures, summarize

STATS_FIGURES = [
    "fig_stats_mlip_bands",
    "fig_stats_small_neb",
    "fig_stats_rgmin",
    "fig_stats_tangent",
    "fig_stats_gpridge",
    "fig_stats_rotation",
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
    "results/csv/gpridge_descriptors_all_uma.csv",
    "results/csv/rotation_invariance_sweep.csv",
]


rule all:
    input:
        "results/checks/unit_tests.ok",
        "results/checks/phase1_summary.json",
        "results/figures/fig_descriptor_scaling.pdf",
        "results/figures/fig_pullback_conditioning.pdf",
        "results/figures/fig_neb_comparison.pdf",
        "results/figures/fig_gpridge_sparse_soap.pdf",
        "results/figures/fig_xtb_reactions.pdf",
        "results/figures/fig_xtb_mep_structures.pdf",
        "results/figures/fig_xtb_wbo_atlas.pdf",
        "results/figures/fig_mlip_baker.pdf",
        "results/figures/fig_mlip_bonding_atlas.pdf",
        "results/figures/fig_claisen_landscape.pdf",
        "results/figures/fig_benchmark_profiles.pdf",
        "results/figures/fig_tangent_ablation.pdf",
        "results/figures/fig_ocineb_gpridge_ladder.pdf",
        "results/figures/fig_rgmin_relax.pdf",
        "results/figures/fig_multisaddle_akmc.pdf",
        "results/figures/fig_spectral_kernel.pdf",
        "results/macros.tex",


rule test_upstream:
    input:
        "vendor/rgdesc/crates/rgdesc-core/src/analysis.rs",
        "vendor/rgsaddle/src/descriptor_band.rs",
    output:
        touch("results/checks/unit_tests.ok"),
    threads: 8
    resources:
        runtime=20,
        mem_mb=12000,
    shell:
        """
        export PATH="$HOME/.cargo/bin:$PATH"
        export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="${{CC:-cc}}"
        cd vendor/rgdesc && cargo test -p rgdesc-core --lib analysis
        cd ../rgsaddle && cargo test --features descriptor,readcon --lib descriptor_band && cargo test --features descriptor,readcon --test descriptor_band_test
        """


rule build_bench:
    input:
        "bench/Cargo.toml",
        "bench/src/main.rs",
        "vendor/rgdesc/crates/rgdesc-core/src/analysis.rs",
        "vendor/rgsaddle/src/descriptor_band.rs",
    output:
        "bench/target/release/rgdesc-neb-bench",
    threads: 8
    resources:
        runtime=20,
        mem_mb=12000,
    shell:
        """
        export PATH="$HOME/.cargo/bin:$PATH"
        export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="${{CC:-cc}}"
        cd bench && cargo build --release
        """


rule bench_scaling:
    input:
        bin="bench/target/release/rgdesc-neb-bench",
    output:
        csv="results/csv/descriptor_scaling.csv",
        meta="results/checks/scaling_meta.json",
    threads: 1
    resources:
        runtime=20,
        mem_mb=4000,
    shell:
        """
        export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1
        {input.bin} --stage scaling --out results
        """


rule bench_pullback:
    input:
        bin="bench/target/release/rgdesc-neb-bench",
    output:
        csv="results/csv/pullback_conditioning.csv",
    threads: 1
    resources:
        runtime=15,
        mem_mb=4000,
    shell:
        """
        export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1
        {input.bin} --stage pullback --out results
        """


rule bench_neb:
    input:
        bin="bench/target/release/rgdesc-neb-bench",
    output:
        csv="results/csv/neb_comparison.csv",
        con_check="results/checks/readcon_roundtrip.json",
    threads: 1
    resources:
        runtime=30,
        mem_mb=4000,
    shell:
        """
        export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1
        {input.bin} --stage neb --out results
        """


rule bench_gpridge:
    input:
        bin="bench/target/release/rgdesc-neb-bench",
    output:
        csv="results/csv/gpridge_sparse_soap.csv",
    threads: 1
    resources:
        runtime=20,
        mem_mb=4000,
    shell:
        """
        export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1
        {input.bin} --stage gpridge --out results
        """


rule bench_xtb:
    input:
        bin="bench/target/release/rgdesc-neb-bench",
    output:
        csv="results/csv/xtb_neb.csv",
    threads: 1
    resources:
        runtime=30,
        mem_mb=4000,
    shell:
        """
        export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1
        export XTB_BIN="/hpchome/rog32/opt/orca-6.1.0/otool_xtb"
        {input.bin} --stage xtb --out results
        """


rule bench_mlip:
    input:
        bin="bench/target/release/rgdesc-neb-bench",
    output:
        csv="results/csv/mlip_neb.csv",
        con_check="results/checks/mlip_readcon_roundtrip.json",
    threads: 8
    resources:
        runtime=30,
        mem_mb=16000,
    shell:
        """
        export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=8
        {input.bin} --stage mlip --out results
        """


rule summarize:
    input:
        scaling="results/csv/descriptor_scaling.csv",
        meta="results/checks/scaling_meta.json",
        pullback="results/csv/pullback_conditioning.csv",
        neb="results/csv/neb_comparison.csv",
        con_check="results/checks/readcon_roundtrip.json",
        gpridge="results/csv/gpridge_sparse_soap.csv",
        xtb="results/csv/xtb_neb.csv",
    output:
        summary="results/checks/phase1_summary.json",
    shell:
        "python scripts/summarize_phase1.py --results results"


rule figures:
    input:
        "results/csv/descriptor_scaling.csv",
        "results/csv/pullback_conditioning.csv",
        "results/csv/neb_comparison.csv",
        "results/csv/gpridge_sparse_soap.csv",
        "results/csv/xtb_neb.csv",
        "results/csv/mlip_neb.csv",
        "results/csv/mlip_ocineb.csv",
        "results/csv/gpridge_baker_ref.csv",
        "results/csv/gpridge_descriptors_all_uma.csv",
        "results/csv/rgmin_descriptor_relax.csv",
        "results/csv/descriptor_tangent_ablation.csv",
        "results/csv/multisaddle_lj7_akmc.csv",
        "results/csv/sylvester_minmode_verify.csv",
        "results/csv/spectral_kernel_bench.csv",
        "results/csv/spectral_kernel_rff.csv",
        "results/csv/rgsafemath_conditioning.csv",
        "results/checks/phase1_summary.json",
    output:
        "results/figures/fig_descriptor_scaling.pdf",
        "results/figures/fig_pullback_conditioning.pdf",
        "results/figures/fig_neb_comparison.pdf",
        "results/figures/fig_gpridge_sparse_soap.pdf",
        "results/figures/fig_xtb_reactions.pdf",
        "results/figures/fig_xtb_mep_structures.pdf",
        "results/figures/fig_xtb_wbo_atlas.pdf",
        "results/figures/fig_mlip_baker.pdf",
        "results/figures/fig_mlip_bonding_atlas.pdf",
        "results/figures/fig_claisen_landscape.pdf",
        "results/figures/fig_benchmark_profiles.pdf",
        "results/figures/fig_tangent_ablation.pdf",
        "results/figures/fig_ocineb_gpridge_ladder.pdf",
        "results/figures/fig_rgmin_relax.pdf",
        "results/figures/fig_multisaddle_akmc.pdf",
        "results/figures/fig_spectral_kernel.pdf",
        "results/macros.tex",
    shell:
        """
        python scripts/generate_figures.py --results results --paired --no-stats
        python scripts/generate_advanced_figures.py --results results
        bash scripts/build_paper_figures_native.sh results/figures
        """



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
    shell:
        "Rscript scripts/stats/run_all.R . $(( {threads} / 4 > 0 ? {threads} / 4 : 1 ))"


rule fetch:
    output:
        touch("results/.fetched"),
    shell:
        "python scripts/fetch_data.py results"
