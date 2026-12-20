#!/usr/bin/env python3
"""Reproducible paired benchmark: Vanilla GPRidge vs Descriptors + GPRidge.

Runs the exact same compiled `gprn` binary (built with `GPR_HAS_RGDESC` + `USE_RGMIN`)
on canonical Baker reactions with UMA-S-1.1 AOTI models (`libuma_engine.so`) across:
  1. `vanilla_pair`      : standard GPRidge (`--gp-active-posterior true --gp-environment-residuals false`)
  2. `rgdesc_soap_resid` : GPRidge + rgdesc SOAP residuals (`--gp-active-posterior true --gp-environment-residuals true`)
  3. Optional `rgdesc_atomic` : GPRidge + rgdesc variational atomic SOAP (`--gp-atomic-environments true`)

Outputs:
  - CSV summary (`results/csv/gpridge_descriptors_uma.csv`)
  - Converged reaction paths (`.con`) for packing into `readcon-db`
  - Full raw logs in a scratch workdir
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import time
from pathlib import Path

BAKER_META: dict[str, dict] = {
    "01_hcn": {"charge": 0, "spin": 1, "in_focal6": True, "n_atoms": 3},
    "02_hcch": {"charge": 0, "spin": 1, "in_focal6": False, "n_atoms": 4},
    "03_h2co": {"charge": 0, "spin": 1, "in_focal6": True, "n_atoms": 4},
    "04_ch3o": {"charge": 0, "spin": 2, "in_focal6": False, "n_atoms": 5},
    "05_cyclopropyl": {"charge": 0, "spin": 2, "in_focal6": False, "n_atoms": 9},
    "06_bicyclobutane": {"charge": 0, "spin": 1, "in_focal6": False, "n_atoms": 10},
    "08_formyloxyethyl": {"charge": 0, "spin": 2, "in_focal6": False, "n_atoms": 11},
    "09_parentdielsalder": {"charge": 0, "spin": 1, "in_focal6": True, "n_atoms": 16},
    "10_tetrazine": {"charge": 0, "spin": 1, "in_focal6": False, "n_atoms": 8},
    "11_trans_butadiene": {"charge": 0, "spin": 1, "in_focal6": False, "n_atoms": 10},
    "12_ethane_h2_abstraction": {"charge": 0, "spin": 1, "in_focal6": False, "n_atoms": 8},
    "13_hf_abstraction": {"charge": 0, "spin": 1, "in_focal6": False, "n_atoms": 8},
    "14_vinyl_alcohol": {"charge": 0, "spin": 1, "in_focal6": True, "n_atoms": 7},
    "15_hocl": {"charge": 0, "spin": 1, "in_focal6": False, "n_atoms": 3},
    "16_h2po4_anion": {"charge": -1, "spin": 1, "in_focal6": False, "n_atoms": 7},
    "17_claisen": {"charge": 0, "spin": 1, "in_focal6": True, "n_atoms": 14},
    "18_silylene_insertion": {"charge": 0, "spin": 1, "in_focal6": False, "n_atoms": 8},
    "19_hnccs": {"charge": 0, "spin": 1, "in_focal6": True, "n_atoms": 5},
    "20_hconh3_cation": {"charge": 1, "spin": 1, "in_focal6": False, "n_atoms": 7},
    "21_acrolein_rot": {"charge": 0, "spin": 1, "in_focal6": False, "n_atoms": 8},
    "22_hconhoh": {"charge": 0, "spin": 1, "in_focal6": False, "n_atoms": 7},
    "23_hcn_h2": {"charge": 0, "spin": 1, "in_focal6": False, "n_atoms": 5},
    "24_h2cnh": {"charge": 0, "spin": 1, "in_focal6": False, "n_atoms": 5},
    "25_hcnh2": {"charge": 0, "spin": 1, "in_focal6": False, "n_atoms": 5},
}

DEFAULT_REACTIONS = [
    # 6 focal Baker reactions first
    "01_hcn",
    "03_h2co",
    "09_parentdielsalder",
    "14_vinyl_alcohol",
    "17_claisen",
    "19_hnccs",
    # Remaining 18 canonical Baker reactions
    "02_hcch",
    "04_ch3o",
    "05_cyclopropyl",
    "06_bicyclobutane",
    "08_formyloxyethyl",
    "10_tetrazine",
    "11_trans_butadiene",
    "12_ethane_h2_abstraction",
    "13_hf_abstraction",
    "15_hocl",
    "16_h2po4_anion",
    "18_silylene_insertion",
    "20_hconh3_cation",
    "21_acrolein_rot",
    "22_hconhoh",
    "23_hcn_h2",
    "24_h2cnh",
    "25_hcnh2",
]


def parse_gprn_log(text: str) -> dict:
    conv_hits = re.findall(r"^Converged:\s*(yes|no)", text, re.M)
    converged = bool(conv_hits and conv_hits[-1] == "yes")

    calls = None
    term_hits = re.findall(r"Oracle calls \(to convergence\):\s*(\d+)", text)
    if term_hits:
        calls = int(term_hits[-1])
    else:
        oc = [int(v) for v in re.findall(r"oracle_calls=(\d+)", text)]
        if oc:
            calls = max(oc)

    barrier = None
    b_hits = re.findall(
        r"(?:Forward barrier|Barrier energy|Barrier|Max energy above reactant)[^:\n]*:\s*([-+0-9.eE]+)",
        text,
    )
    if b_hits:
        barrier = float(b_hits[-1])

    max_force = None
    f_hits = re.findall(r"(?:Max force|Final max force|CI max force)[^:\n]*:\s*([-+0-9.eE]+)", text)
    if f_hits:
        max_force = float(f_hits[-1])
    else:
        ci_f = [float(v) for v in re.findall(r"ci_true_Fmax=([0-9.eE+-]+)", text) if v != "inf"]
        if ci_f:
            max_force = ci_f[-1]

    kernels_selected = re.findall(
        r"Active kernel evidence:\s+(\S+)\s+NLML\s+\S+\s+geometry_LOO\s+\S+\s+optimized\s+\d+\s+selected\s+1",
        text,
    )
    n_soap_selected = sum(1 for k in kernels_selected if "soap" in k)

    index1 = None
    idx_hits = re.findall(r"Climbing-image index certificate:\s*(.*)", text)
    if idx_hits:
        index1 = idx_hits[-1].strip()

    return {
        "converged": converged,
        "oracle_calls": calls,
        "barrier_eV": barrier,
        "max_force_eV_A": max_force,
        "n_soap_selected": n_soap_selected,
        "selected_kernels": "|".join(sorted(set(kernels_selected))),
        "index_cert": index1 or "",
    }


def run_one(
    gprn_bin: Path,
    uma_so: Path,
    uma_dir: Path,
    baker_dir: Path,
    rgsaddle_so: Path | None,
    workdir: Path,
    paths_out: Path,
    label: str,
    arm: str,
    timeout_s: int,
    device: str,
    n_images: int,
    threads: int,
) -> dict:
    meta = BAKER_META[label]
    reactant = baker_dir / label / "reactant.con"
    product = baker_dir / label / "product.con"
    model = uma_dir / f"{label}.pt2"
    run_dir = workdir / f"{label}__{arm}"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_con = paths_out / f"gpridge_{arm}_{label}.con"

    cmd = [
        str(Path(gprn_bin).resolve()),
        "--reactant", str(reactant),
        "--product", str(product),
        "--potential", "uma",
        "--oracle-path", "engine",
        "--potential-library", str(uma_so),
        "--model", str(model),
        "--task-name", "omol",
        "--uma-charge", str(meta["charge"]),
        "--uma-spin", str(meta["spin"]),
        "--device", device,
        "--nebmode", "gp_oie",
        "--use-mmf", "false",
        "--nimages", str(n_images),
        "--max-iterations", "200",
        "--converged-force", "0.0514221",
        "--convergence-force-norm", "max_force_on_atom",
        "--climbing-image", "true",
        "--climbing-image-converged-only", "true",
        "--spring-constant", "5.0",
        "--geometric-spring", "false",
        "--idpp", "true",
        "--sidpp", "true",
        "--sidpp-geodesic", "true",
        "--seed-full-chain", "true",
        "--gp-model-profile", "gprd_zbl",
        "--gp-zbl-prior-mean", "true",
        "--gp-drift-budget", "true",
        "--kernel-support-freezes-band", "false",
        "--gp-nonperiodic", "true",
        "--gp-prior-mean-statistic", "max",
        "--gp-adaptive-prune", "true",
        "--gp-adaptive-prune-max", "64",
        "--gp-hssvd", "false",
        "--ls-prior", "true",
        "--gp-learn-noise", "false",
        "--irc-certificate", "false",
        "--hyperparameter-mode", "rgmin:lbfgs",
        "--neb-band-engine", "rg-lbfgs",
        "--band-refinements", "1",
        "--linalg-threads", str(threads),
        "--kernel-threads", "1",
        "--gp-report-level", "1",
        "--seed", "42",
        "--write-con", str(out_con.resolve()),
    ]

    if rgsaddle_so is not None and rgsaddle_so.is_file():
        cmd += ["--rgsaddle-library", str(rgsaddle_so), "--index-test", "lanczos"]

    if arm == "vanilla_pair":
        cmd += [
            "--gp-active-posterior", "true",
            "--gp-environment-residuals", "false",
            "--gp-atomic-environments", "false",
        ]
    elif arm == "rgdesc_soap_resid":
        cmd += [
            "--gp-active-posterior", "true",
            "--gp-environment-residuals", "true",
            "--gp-atomic-environments", "false",
        ]
    elif arm == "rgdesc_soap_matern52":
        cmd += [
            "--gp-active-posterior", "true",
            "--gp-environment-residuals", "true",
            "--gp-atomic-environments", "false",
        ]
    elif arm in ("metric_soap", "metric_soap_only"):
        # The Bochner-Matern pullback kernel of the Methods: offered next to
        # the pair kernel and kept when the evidence prefers it, or forced.
        cmd += [
            "--gp-active-posterior", "true",
            "--gp-environment-residuals", "false",
            "--gp-atomic-environments", "false",
            "--gp-metric-kernel", "soap",
            "--gp-metric-kernel-only", "true" if arm == "metric_soap_only" else "false",
        ]
    elif arm == "rgdesc_atomic":
        cmd += [
            "--gp-active-posterior", "false",
            "--gp-environment-residuals", "false",
            "--gp-atomic-environments", "true",
        ]
    elif arm == "classic_pair":
        cmd += [
            "--gp-active-posterior", "false",
            "--gp-environment-residuals", "false",
            "--gp-atomic-environments", "false",
            "--gp-manifold-chart", "false",
        ]
    elif arm == "manifold_chart":
        cmd += [
            "--gp-active-posterior", "false",
            "--gp-environment-residuals", "false",
            "--gp-atomic-environments", "false",
            "--gp-manifold-chart", "true",
        ]
    elif arm == "manifold_soap_resid":
        cmd += [
            "--gp-active-posterior", "true",
            "--gp-environment-residuals", "true",
            "--gp-atomic-environments", "false",
            "--gp-manifold-chart", "true",
        ]
    else:
        raise ValueError(f"Unknown arm: {arm}")

    env = os.environ.copy()
    home = Path.home()
    torch_lib = home / "Git/Github/OmniPotentRPC/rgpot/.pixi/envs/umaenginebld/lib/python3.14/site-packages/torch/lib"
    torch_lib_alt = home / ".micromamba/envs/cookbook-metatomic-plumed/lib/python3.12/site-packages/torch/lib"
    build_ld = [str(gprn_bin.parent)]
    if (gprn_bin.parent / "schema").is_dir():
        build_ld.append(str(gprn_bin.parent / "schema"))
    subproj_dir = gprn_bin.parent / "subprojects"
    readcon_core_so = None
    if subproj_dir.is_dir():
        for d in sorted(subproj_dir.iterdir()):
            if d.is_dir():
                build_ld.append(str(d))
                if d.name.startswith("readcon-core") and (d / "libreadcon_core.so").is_file():
                    readcon_core_so = d / "libreadcon_core.so"
                if (d / "CppCore").is_dir():
                    build_ld.append(str(d / "CppCore"))
    fallback_ld = [
        str(home / ".pixi/envs/capnproto/lib"),
        str(home / ".micromamba/envs/cookbook-ml-mm/lib"),
    ]
    if readcon_core_so is not None and not env.get("LD_PRELOAD"):
        env["LD_PRELOAD"] = str(readcon_core_so)
    if torch_lib.is_dir():
        fallback_ld.append(str(torch_lib))
    if torch_lib_alt.is_dir():
        fallback_ld.append(str(torch_lib_alt))
    caller_ld = [env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []
    env["LD_LIBRARY_PATH"] = ":".join(build_ld + caller_ld + fallback_ld)
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["GPR_ENVIRONMENT_MATERN52"] = "1" if arm == "rgdesc_soap_matern52" else "0"

    log_path = run_dir / "gprn.log"
    t0 = time.monotonic()
    rc = -1
    timed_out = False
    with log_path.open("w") as lf:
        try:
            proc = subprocess.run(
                cmd,
                cwd=run_dir,
                stdout=lf,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
                env=env,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = 124
            timed_out = True
    wall_s = time.monotonic() - t0
    log_text = log_path.read_text(errors="replace")
    parsed = parse_gprn_log(log_text)

    row = {
        "label": label,
        "in_focal6": meta["in_focal6"],
        "n_atoms": meta["n_atoms"],
        "arm": arm,
        "returncode": rc,
        "timed_out": timed_out,
        "converged": parsed["converged"],
        "oracle_calls": parsed["oracle_calls"] if parsed["oracle_calls"] is not None else -1,
        "wall_s": round(wall_s, 3),
        "barrier_eV": "" if parsed["barrier_eV"] is None else f"{parsed['barrier_eV']:.6f}",
        "max_force_eV_A": "" if parsed["max_force_eV_A"] is None else f"{parsed['max_force_eV_A']:.6f}",
        "n_soap_selected": parsed["n_soap_selected"],
        "selected_kernels": parsed["selected_kernels"],
        "index_cert": parsed["index_cert"],
        "con_path": str(out_con) if out_con.is_file() else "",
    }
    print(
        f"[{label:24s} | {arm:18s}] rc={rc} conv={row['converged']} "
        f"calls={row['oracle_calls']} wall={wall_s:.1f}s soap_sel={row['n_soap_selected']} "
        f"kernels={row['selected_kernels']}",
        flush=True,
    )
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    home = Path.home()
    ap.add_argument(
        "--gprn",
        type=Path,
        default=home / "Git/Github/TheochemUI/gpr_optim/build_rgdesc_gprn/gprn",
    )
    ap.add_argument(
        "--uma-so",
        type=Path,
        default=home / "var/scratch/rgpot_engines_build/CppCore/rgpot/UmaPot/libuma_engine.so",
    )
    ap.add_argument(
        "--uma-dir",
        type=Path,
        default=home / "Git/Github/TheochemUI/gpr_optim_repro/data/uma/baker24_fr",
    )
    ap.add_argument(
        "--baker-dir",
        type=Path,
        default=home / "Git/Github/TheochemUI/gpr_optim_repro/data/baker/endpoints-irc",
    )
    ap.add_argument(
        "--rgsaddle-so",
        type=Path,
        default=home / "Git/Github/OmniPotentRPC/rgsaddle/target/x86_64-unknown-linux-gnu/release/librgsaddle.so",
    )
    ap.add_argument("--reactions", nargs="+", default=DEFAULT_REACTIONS)
    ap.add_argument("--arms", nargs="+", default=["vanilla_pair", "rgdesc_soap_resid"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--nimages", type=int, default=7)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument(
        "--out-csv",
        type=Path,
        default=home / "Git/Github/HaoZeke/rgdesc_neb_repro/results/csv/gpridge_descriptors_uma.csv",
    )
    ap.add_argument(
        "--paths-out",
        type=Path,
        default=home / "Git/Github/HaoZeke/rgdesc_neb_repro/results/paths",
    )
    ap.add_argument(
        "--workdir",
        type=Path,
        default=home / "var/scratch/gpridge_desc_baker24",
    )
    args = ap.parse_args()

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.paths_out.mkdir(parents=True, exist_ok=True)
    args.workdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for label in args.reactions:
        for arm in args.arms:
            row = run_one(
                gprn_bin=args.gprn,
                uma_so=args.uma_so,
                uma_dir=args.uma_dir,
                baker_dir=args.baker_dir,
                rgsaddle_so=args.rgsaddle_so,
                workdir=args.workdir,
                paths_out=args.paths_out,
                label=label,
                arm=arm,
                timeout_s=args.timeout,
                device=args.device,
                n_images=args.nimages,
                threads=args.threads,
            )
            rows.append(row)
            fieldnames = list(rows[0].keys())
            with args.out_csv.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(rows)

    print(f"\nWrote {len(rows)} rows to {args.out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
