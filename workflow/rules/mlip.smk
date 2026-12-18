"""MLIP engines, models and data for the UMA and PET-MAD stages.

Nothing here comes from a prebuilt path on one host. From the pinned rgpot
and gpridge checkouts (config/pins.yaml) the rules

1. install the pixi environments the pinned revisions lock
   (``pixi_env``): rgpot's ``umaenginebld`` (engine build and runtime) and
   ``umaexport`` (UMA tracing), gpridge's ``petmad-assets`` (PET-MAD);
2. copy the Baker-24 endpoints and reference saddles out of gpridge's
   bench_data and check them against config/baker24.sha256 (``baker_data``);
3. build ``libuma_engine.so`` and ``libmetatomic_engine.so`` with meson
   (``build_mlip_engines``);
4. fetch the UMA checkpoint into the Hugging Face cache once
   (``fetch_uma``) and trace one AOTI package per Baker reaction at its
   reference saddle (``uma_package``);
5. export the PET-MAD TorchScript model with upet (``petmad_model``);
6. check both engines on one Baker endpoint against the eager models
   (``mlip_reference``, ``mlip_smoke``).

Each environment's prefix is written to a marker file, so the benchmark rules
find torch, capnp and xtb through rule outputs rather than through site keys.
"""

import os

MLIP_CFG = config["mlip"]
RGPOT = f"{UP}/rgpot"
GPRIDGE = f"{UP}/gpridge"
MLIP = f"{WORK}/mlip"
BAKER = f"{MLIP}/baker"
BAKER_LABELS = list(MLIP_CFG["baker"])
FOCAL = list(MLIP_CFG["focal"])
ENGINE_ENV = MLIP_CFG["engine_env"]
EXPORT_ENV = MLIP_CFG["export_env"]
PETMAD_ENV = MLIP_CFG["petmad_env"]
_PM = MLIP_CFG["petmad"]
PETMAD_PT = f"{MLIP}/petmad/{_PM['model']}-{_PM['size']}-v{_PM['version']}.pt"
UMA_SO = f"{RGPOT}/build-engines/CppCore/rgpot/UmaPot/libuma_engine.so"
MTA_SO = f"{RGPOT}/build-engines/CppCore/rgpot/MetatomicPot/libmetatomic_engine.so"
SCHEMA = f"{RGPOT}/CppCore/rgpot/rpc/Potentials.capnp"


def env_prefix_file(repo, env):
    return f"{UP}/{repo}/.env-{env}.prefix"


def pixi_bin():
    """The pixi executable; a site may name one when PATH has an old pixi."""
    return os.path.expanduser(config.get("pixi", "pixi"))


def toolchain():
    """Shell line that puts the site's compilers, Rust and capnp on PATH,
    then the tools site_toolchain installs with cargo."""
    return (
        config.get("toolchain", ":")
        + f'; export PATH="{os.path.abspath(TOOLROOT)}/bin:$PATH"'
    )


def extra_toolchain(rule):
    """Shell line a site runs after `toolchain` in one rule only."""
    return config.get("extra_toolchain", {}).get(rule, ":")


# Marker of the site toolchain: what the site config's eb_local list installs
# on top of EESSI with eb-local (stackhands). Empty list, nothing to install.
TOOLCHAIN = f"{WORK}/toolchain/.installed"
# Rust tools the builds need and EESSI lacks, installed with cargo from
# crates.io with their own Cargo.lock: cbindgen generates the anneal C header
# in gpridge's build (anneal requires >= 0.29).
TOOLROOT = f"{WORK}/toolchain"
CARGO_TOOLS = {"cbindgen": "0.29.4"}


rule site_toolchain:
    """Install the site's missing modules on top of EESSI with eb-local.

    eb-local builds on a node-local disk and installs into the user's
    EESSI-extend prefix, one tree per CPU target, so the profile runs this on
    the node type that runs the builds. A recipe named by path is one this
    repository carries (config/easyconfigs/); a bare name is looked up in
    EasyBuild's own easyconfigs.
    """
    input:
        [r for r in config.get("eb_local", []) if "/" in r],
    output:
        touch(TOOLCHAIN),
    log:
        "results/stage_logs/site_toolchain.log",
    benchmark:
        "results/benchmarks/site_toolchain.tsv",
    threads: 8
    params:
        recipes=lambda wc: " ".join(config.get("eb_local", [])),
        eb_local=lambda wc: os.path.expanduser(config.get("eb_local_bin", "eb-local")),
        site_file=lambda wc: config.get("eb_local_config", ""),
        toolchain=lambda wc: toolchain(),
        cargo_tools=" ".join(f"{k}@{v}" for k, v in CARGO_TOOLS.items()),
    shell:
        """
        [ -z "{params.site_file}" ] || export EB_LOCAL_CONFIG="$PWD/{params.site_file}"
        for r in {params.recipes}; do
          case "$r" in */*) r="$PWD/$r";; esac
          {params.eb_local} "$r" --robot >> {log} 2>&1 || {{ tail -n 60 {log}; exit 1; }}
        done
        [ -z "{params.recipes}" ] || {params.eb_local} list >> {log} 2>&1
        {params.toolchain}
        for t in {params.cargo_tools}; do
          cargo install --locked --root {TOOLROOT} "$t" >> {log} 2>&1 || {{ tail -n 60 {log}; exit 1; }}
        done
        cbindgen --version | tee -a {log}
        """



GPRIDGE_TOOLCHAIN = f"{WORK}/toolchain/.gpridge-installed"


rule gpridge_toolchain:
    """Install the modules only the GPRidge build loads (gpridge_eb_local)."""
    input:
        TOOLCHAIN,
        [r for r in config.get("gpridge_eb_local", []) if "/" in r],
    output:
        touch(GPRIDGE_TOOLCHAIN),
    log:
        "results/stage_logs/gpridge_toolchain.log",
    benchmark:
        "results/benchmarks/gpridge_toolchain.tsv",
    threads: 8
    params:
        recipes=lambda wc: " ".join(config.get("gpridge_eb_local", [])),
        eb_local=lambda wc: os.path.expanduser(config.get("eb_local_bin", "eb-local")),
        site_file=lambda wc: config.get("eb_local_config", ""),
    shell:
        """
        [ -z "{params.site_file}" ] || export EB_LOCAL_CONFIG="$PWD/{params.site_file}"
        : > {log}
        for r in {params.recipes}; do
          case "$r" in */*) r="$PWD/$r";; esac
          {params.eb_local} "$r" --robot >> {log} 2>&1 || {{ tail -n 60 {log}; exit 1; }}
        done
        """

def smoke_reference():
    """The stored reference; the freshly computed one until it is stored."""
    stored = "config/mlip_smoke_reference.json"
    return stored if os.path.exists(stored) else "results/checks/mlip_reference.json"


def uma_packages(labels):
    return [f"{MLIP}/uma/{label}.pt2" for label in labels]


# Every input an MLIP stage or a gprn shard needs at run time.
MLIP_RUNTIME = [
    env_prefix_file("rgpot", ENGINE_ENV),
    UMA_SO,
    MTA_SO,
    f"{BAKER}/.verified",
    PETMAD_PT,
]


def mlip_env():
    """Shell exports for the MLIP engines, models, xtb and capnp.

    The torch, metatomic, metatensor and vesin libraries come from the
    ``umaenginebld`` environment the engines were built in; capnp and xtb come
    from the same environment.
    """
    eng = env_prefix_file("rgpot", ENGINE_ENV)
    return (
        f'MLIP_ENV="$(cat {eng})"; SP="$(echo "$MLIP_ENV"/lib/python3.*/site-packages)"; '
        f'export RGPOT_UMA_SO="$PWD/{UMA_SO}" RGPOT_METATOMIC_SO="$PWD/{MTA_SO}" '
        f'RGPOT_CAPNP="$MLIP_ENV/bin/capnp" RGPOT_SCHEMA="$PWD/{SCHEMA}" '
        f'XTB_BIN="$MLIP_ENV/bin/xtb" BAKER_ROOT="$PWD/{BAKER}/endpoints-irc" '
        f'UMA_BAKER_DIR="$PWD/{MLIP}/uma" PETMAD_MODEL="$PWD/{PETMAD_PT}" '
        f'RGPOT_CACHE_DIR="$PWD/{MLIP}/rgpot-cache"; '
        'TV="$(ls -d "$SP"/metatomic/torch/torch-*/ | sort -V | tail -n 1 | xargs basename)"; '
        'export LD_LIBRARY_PATH="$SP/torch/lib:$SP/vesin/lib:$SP/metatensor/core/lib:'
        '$SP/metatensor/torch/$TV/lib:$SP/metatomic/torch/$TV/lib:'
        '$MLIP_ENV/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"; '
        "export RAYON_NUM_THREADS=1 OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} "
        "OPENBLAS_NUM_THREADS={threads}"
    )


wildcard_constraints:
    label="|".join(BAKER_LABELS),


# rgpot's umaexport and gpridge's petmad-assets environments take scipy from
# PyPI with no conda C++ runtime, and the scipy wheel needs a libstdc++ newer
# than an EL9 system has (CXXABI_1.3.15). Both run with the libstdc++ and
# libgcc_s of the umaenginebld environment (conda-forge, rgpot's lock) in
# front, and with nothing else from that environment.
CXXRT = f"{MLIP}/cxxrt"


rule cxx_runtime:
    input:
        env_prefix_file("rgpot", ENGINE_ENV),
    output:
        touch(f"{CXXRT}/.linked"),
    shell:
        """
        eng="$(cat {input})"
        mkdir -p {CXXRT}
        for l in libstdc++.so.6 libgcc_s.so.1; do ln -sfn "$eng/lib/$l" {CXXRT}/$l; done
        ls -l {CXXRT}
        """


rule pixi_env:
    """Install one environment from the pixi.lock of a pinned checkout."""
    input:
        f"{UP}/{{repo}}/.pinned",
    output:
        f"{UP}/{{repo}}/.env-{{env}}.prefix",
    wildcard_constraints:
        repo="rgpot|gpridge",
    benchmark:
        "results/benchmarks/pixi_env_{repo}_{env}.tsv",
    params:
        pixi=lambda wc: pixi_bin(),
    shell:
        """
        cd {UP}/{wildcards.repo}
        {params.pixi} install --locked -e {wildcards.env}
        {params.pixi} run --frozen -e {wildcards.env} printenv CONDA_PREFIX > .env-{wildcards.env}.prefix.tmp
        mv .env-{wildcards.env}.prefix.tmp .env-{wildcards.env}.prefix
        """


rule baker_data:
    """Baker-24 IRC endpoints and reference saddles from the pinned gpridge."""
    input:
        f"{GPRIDGE}/.pinned",
        sums="config/baker24.sha256",
    output:
        touch(f"{BAKER}/.verified"),
    shell:
        """
        rm -rf {BAKER}/endpoints-irc {BAKER}/reference_saddles
        mkdir -p {BAKER}
        cp -r {GPRIDGE}/bench_data/baker/endpoints-irc {GPRIDGE}/bench_data/baker/reference_saddles {BAKER}/
        (cd {BAKER} && sha256sum --quiet -c ../../../{input.sums})
        echo "baker-24: $(grep -c . {input.sums}) files match {input.sums}"
        """


rule build_mlip_engines:
    """libuma_engine.so and libmetatomic_engine.so from the pinned rgpot."""
    input:
        f"{RGPOT}/.pinned",
        env_prefix_file("rgpot", ENGINE_ENV),
    output:
        uma=UMA_SO,
        mta=MTA_SO,
    log:
        "results/stage_logs/build_mlip_engines.log",
    benchmark:
        "results/benchmarks/build_mlip_engines.tsv",
    threads: 16
    params:
        pixi=lambda wc: pixi_bin(),
        env=ENGINE_ENV,
    shell:
        """
        cd {RGPOT}
        rm -rf build-engines
        /usr/bin/time -v {params.pixi} run --frozen -e {params.env} bash -euo pipefail -c '
          PURELIB=$(python -c "import sysconfig; print(sysconfig.get_paths()[\\"purelib\\"])")
          export CMAKE_PREFIX_PATH="$PURELIB/torch/share/cmake${{CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}}"
          export LD_LIBRARY_PATH="$PURELIB/torch/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
          meson setup build-engines --buildtype=release -Dwith_tests=false -Dwith_examples=false \
            -Dwith_metatomic=true -Dwith_rpc=true -Dwith_cache=false
          meson compile -C build-engines -j {threads} uma_engine metatomic_engine
          echo "rgpot $(git rev-parse HEAD) torch $(python -c "import torch; print(torch.__version__)")"
        ' > ../../{log} 2>&1
        cd ../..
        ls -l {output.uma} {output.mta}
        grep -E "Maximum resident|Elapsed|^rgpot " {log}
        """


rule fetch_uma:
    """UMA checkpoint and references into the Hugging Face cache (network)."""
    input:
        f"{RGPOT}/.pinned",
        env_prefix_file("rgpot", EXPORT_ENV),
        f"{CXXRT}/.linked",
        script="scripts/mlip/fetch_uma.py",
    output:
        f"{MLIP}/uma/checkpoint.json",
    benchmark:
        "results/benchmarks/fetch_uma.tsv",
    params:
        pixi=lambda wc: pixi_bin(),
        env=EXPORT_ENV,
        model=MLIP_CFG["uma"]["model"],
    shell:
        """
        export LD_LIBRARY_PATH="$PWD/{CXXRT}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
        cd {RGPOT}
        {params.pixi} run --frozen -e {params.env} python ../../{input.script} \
          --rgpot . --model {params.model} --out ../../{output}
        """


rule uma_package:
    """One UMA AOTI package per Baker reaction, traced at its reference saddle.

    The package is compiled for the CPU of the node that traces it, so the
    profiles run this rule on the node type that runs the benchmarks.
    """
    input:
        f"{RGPOT}/.pinned",
        env_prefix_file("rgpot", EXPORT_ENV),
        f"{CXXRT}/.linked",
        ckpt=f"{MLIP}/uma/checkpoint.json",
        baker=f"{BAKER}/.verified",
    output:
        f"{MLIP}/uma/{{label}}.pt2",
    log:
        f"{MLIP}/uma/{{label}}.export.log",
    benchmark:
        f"results/benchmarks/uma_package_{{label}}.tsv",
    threads: 1
    params:
        pixi=lambda wc: pixi_bin(),
        env=EXPORT_ENV,
        model=MLIP_CFG["uma"]["model"],
        task=MLIP_CFG["uma"]["task"],
        box=MLIP_CFG["uma"]["molecular_box"],
        dtype=MLIP_CFG["uma"]["dtype"],
        charge=lambda wc: MLIP_CFG["baker"][wc.label][0],
        spin=lambda wc: MLIP_CFG["baker"][wc.label][1],
    shell:
        """
        top=$PWD
        scratch="$top/{MLIP}/uma/_scratch/{wildcards.label}"
        rm -rf "$scratch"; mkdir -p "$scratch/inductor"
        export LD_LIBRARY_PATH="$top/{CXXRT}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
        cd {RGPOT}
        HF_HUB_OFFLINE=1 TMPDIR="$scratch" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor" \
        OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} \
        /usr/bin/time -v {params.pixi} run --frozen -e {params.env} python scripts/export_uma_aoti.py \
          --model {params.model} --task {params.task} --dtype {params.dtype} \
          --atoms "$top/{BAKER}/reference_saddles/{wildcards.label}.xyz" \
          --charge {params.charge} --spin {params.spin} --label {wildcards.label} \
          --molecular-box {params.box} --out "$top/{output}" > "$top/{log}" 2>&1
        rm -rf "$scratch"
        grep -E "Maximum resident|Elapsed" "$top/{log}"
        """


rule petmad_model:
    """PET-MAD TorchScript model, written by upet from its published checkpoint."""
    input:
        f"{GPRIDGE}/.pinned",
        env_prefix_file("gpridge", PETMAD_ENV),
        f"{CXXRT}/.linked",
    output:
        model=PETMAD_PT,
        sha=f"{PETMAD_PT}.sha256",
    benchmark:
        "results/benchmarks/petmad_model.tsv",
    params:
        pixi=lambda wc: pixi_bin(),
        env=PETMAD_ENV,
        model=_PM["model"],
        size=_PM["size"],
        version=_PM["version"],
    shell:
        """
        top=$PWD
        mkdir -p $(dirname {output.model})
        export LD_LIBRARY_PATH="$top/{CXXRT}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
        cd {GPRIDGE}
        {params.pixi} run --frozen -e {params.env} python -c "
import upet
upet.save_upet(model='{params.model}', size='{params.size}', version='{params.version}', output='$top/{output.model}')
"
        cd "$top"
        sha256sum {output.model} | tee {output.sha}
        """


rule mlip_reference:
    """Eager UMA and PET-MAD energy and forces for the smoke endpoint.

    The stored copy, config/mlip_smoke_reference.json, is this output; rerun
    the rule and copy it there after a model or pin change.
    """
    input:
        env_prefix_file("rgpot", EXPORT_ENV),
        env_prefix_file("gpridge", PETMAD_ENV),
        f"{CXXRT}/.linked",
        ckpt=f"{MLIP}/uma/checkpoint.json",
        baker=f"{BAKER}/.verified",
        petmad=PETMAD_PT,
        script="scripts/mlip/reference.py",
    output:
        "results/checks/mlip_reference.json",
    benchmark:
        "results/benchmarks/mlip_reference.tsv",
    threads: 1
    params:
        pixi=lambda wc: pixi_bin(),
        label=MLIP_CFG["smoke"]["label"],
        endpoint=MLIP_CFG["smoke"]["endpoint"],
        charge=lambda wc: MLIP_CFG["baker"][MLIP_CFG["smoke"]["label"]][0],
        spin=lambda wc: MLIP_CFG["baker"][MLIP_CFG["smoke"]["label"]][1],
        model=MLIP_CFG["uma"]["model"],
        task=MLIP_CFG["uma"]["task"],
        dtype=MLIP_CFG["uma"]["dtype"],
    shell:
        """
        top=$PWD
        con="$top/{BAKER}/endpoints-irc/{params.label}/{params.endpoint}.con"
        tmp="$top/{MLIP}/reference"; mkdir -p "$tmp"
        (cd {RGPOT} && LD_LIBRARY_PATH="$top/{CXXRT}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 {params.pixi} run --frozen -e {EXPORT_ENV} \
          python "$top/{input.script}" --backend uma --rgpot . --structure "$con" \
          --charge {params.charge} --spin {params.spin} --model {params.model} --task {params.task} \
          --dtype {params.dtype} --out "$tmp/uma.json")
        (cd {GPRIDGE} && LD_LIBRARY_PATH="$top/{CXXRT}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}" OMP_NUM_THREADS=1 {params.pixi} run --frozen -e {PETMAD_ENV} \
          python "$top/{input.script}" --backend petmad --structure "$con" \
          --model-path "$top/{input.petmad}" --out "$tmp/petmad.json")
        python -c "
import json, sys
out = {{'label': '{params.label}', 'endpoint': '{params.endpoint}',
       'uma': json.load(open('$tmp/uma.json')), 'metatomic': json.load(open('$tmp/petmad.json'))}}
json.dump(out, open('{output}', 'w'), indent=2)
"
        """


rule mlip_smoke:
    """Each engine on one Baker endpoint against the stored eager reference."""
    input:
        MLIP_RUNTIME,
        uma_packages([MLIP_CFG["smoke"]["label"]]),
        script="scripts/mlip/engine_smoke.py",
        reference=lambda wc: smoke_reference(),
    output:
        "results/checks/mlip_smoke.json",
    log:
        "results/stage_logs/mlip_smoke.log",
    benchmark:
        "results/benchmarks/mlip_smoke.tsv",
    threads: 1
    params:
        env=lambda wc, threads: mlip_env().format(threads=threads),
        label=MLIP_CFG["smoke"]["label"],
        endpoint=MLIP_CFG["smoke"]["endpoint"],
        charge=lambda wc: MLIP_CFG["baker"][MLIP_CFG["smoke"]["label"]][0],
        spin=lambda wc: MLIP_CFG["baker"][MLIP_CFG["smoke"]["label"]][1],
        etol=MLIP_CFG["smoke"]["energy_tol_eV"],
        ftol=MLIP_CFG["smoke"]["force_tol_eV_A"],
    shell:
        """
        {params.env}
        "$MLIP_ENV/bin/python" {input.script} --capnp "$RGPOT_CAPNP" --schema "$RGPOT_SCHEMA" \
          --uma-so "$RGPOT_UMA_SO" --uma-pt2 "$UMA_BAKER_DIR/{params.label}.pt2" \
          --metatomic-so "$RGPOT_METATOMIC_SO" --petmad "$PETMAD_MODEL" \
          --structure "$BAKER_ROOT/{params.label}/{params.endpoint}.con" \
          --charge {params.charge} --spin {params.spin} --reference {input.reference} \
          --energy-tol {params.etol} --force-tol {params.ftol} --out {output} > {log} 2>&1 \
          || {{ cat {log}; exit 1; }}
        cat {log}
        """
