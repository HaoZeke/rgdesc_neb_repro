"""Snakemake DAG for the rgdesc + rgsaddle reproducibility package.

Everything — building the benchmark binary, executing each benchmark stage on
Slurm compute nodes (`--profile profiles/elja` or `profiles/terra`), checking
invariants, generating vector PDFs + LaTeX numeric macros, and fetching/archiving
private Hugging Face records — is orchestrated exclusively through Snakemake.
"""

localrules: all, fetch, figures, summarize


rule all:
    input:
        "results/checks/phase1_summary.json",
        "results/figures/fig_descriptor_scaling.pdf",
        "results/figures/fig_pullback_conditioning.pdf",
        "results/figures/fig_neb_comparison.pdf",
        "results/macros.tex",


rule build_bench:
    input:
        "bench/Cargo.toml",
        "bench/src/main.rs",
    output:
        "bench/target/release/rgdesc-neb-bench",
    threads: 8
    resources:
        runtime=20,
        mem_mb=8000,
    shell:
        """
        export PATH="$HOME/.cargo/bin:$PATH"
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
    threads: 1
    resources:
        runtime=30,
        mem_mb=4000,
    shell:
        """
        export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1
        {input.bin} --stage neb --out results
        """


rule summarize:
    input:
        scaling="results/csv/descriptor_scaling.csv",
        meta="results/checks/scaling_meta.json",
        pullback="results/csv/pullback_conditioning.csv",
        neb="results/csv/neb_comparison.csv",
    output:
        summary="results/checks/phase1_summary.json",
    shell:
        "python scripts/summarize_phase1.py --results results"


rule figures:
    input:
        "results/csv/descriptor_scaling.csv",
        "results/csv/pullback_conditioning.csv",
        "results/csv/neb_comparison.csv",
        "results/checks/phase1_summary.json",
    output:
        "results/figures/fig_descriptor_scaling.pdf",
        "results/figures/fig_pullback_conditioning.pdf",
        "results/figures/fig_neb_comparison.pdf",
        "results/macros.tex",
    shell:
        "python scripts/generate_figures.py --results results"


rule fetch:
    output:
        touch("results/.fetched"),
    shell:
        "python scripts/fetch_data.py results"
