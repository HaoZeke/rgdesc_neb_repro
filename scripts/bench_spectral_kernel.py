#!/usr/bin/env python3
"""
Benchmark SpectralMaternPullbackKernel (Bochner Student-t Matérn-5/2 & 7/2
descriptor-Jacobian pullback + anchor Frobenius scale normalization +
nullspace-completing isotropic Matérn-5/2 residual + exact-gradient RFF)
against Squared-Exponential Pullback and Cartesian Matérn-5/2 on REAL
UMA-S-1.1 Claisen (14 atoms) and Diels-Alder (16 atoms) reaction bands.

Outputs:
  results/csv/spectral_kernel_bench.csv
  results/csv/spectral_kernel_rff.csv
  results/figures/fig_spectral_kernel.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import readcon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from chemparseplot.plot.journal import (
    JournalPreset, apply_style, cm, journal_figure, label_panels, save_figure,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_advanced_figures import NAT_COMP_SCI, _read_con

TEAL = "#1B7878"
CORAL = "#C85A32"
INDIGO = "#2E4057"
COPPER = "#B86B27"
SLATE = "#5C6B73"


def read_con_frames(path: Path) -> list[dict]:
    frames = []
    for fr in _read_con(path):
        frames.append({
            "pos": fr["positions"].reshape(-1),
            "grad": -fr["forces"].reshape(-1),
            "energy": float(fr["energy"]),
            "n_atoms": len(fr["atoms"]),
        })
    return frames


def morse_pair_chart(x: np.ndarray, alpha: float = 1.6) -> tuple[np.ndarray, np.ndarray]:
    """Differentiable E(3)-invariant Morse-pair descriptor chart Phi(x) and exact Jacobian J(x)."""
    n = len(x) // 3
    r = x.reshape(n, 3)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    m = len(pairs)
    z = np.empty(m, dtype=float)
    jac = np.zeros((m, 3 * n), dtype=float)
    for idx, (i, j) in enumerate(pairs):
        d = r[i] - r[j]
        dist = float(np.linalg.norm(d))
        val = np.exp(-alpha * dist)
        z[idx] = val
        if dist > 1e-12:
            g = (-alpha * val / dist) * d
            jac[idx, 3 * i : 3 * i + 3] = g
            jac[idx, 3 * j : 3 * j + 3] = -g
    return z, jac


def radial_jets(q: float, sf2: float, kind: str) -> tuple[float, float, float]:
    """Return (rho(q), rho'(q), rho''(q)) for SE, Matern52, or Matern72."""
    qc = max(0.0, q)
    if kind == "se":
        e = sf2 * np.exp(-0.5 * qc)
        return e, -0.5 * e, 0.25 * e
    if kind == "matern52":
        r = np.sqrt(5.0 * qc)
        e = sf2 * np.exp(-r)
        return (1.0 + r + r * r / 3.0) * e, -(5.0 / 6.0) * (1.0 + r) * e, (25.0 / 12.0) * e
    if kind == "matern72":
        r = np.sqrt(7.0 * qc)
        r2 = r * r
        e = sf2 * np.exp(-r)
        return (
            (1.0 + r + 0.4 * r2 + r2 * r / 15.0) * e,
            -(7.0 / 30.0) * (3.0 + 3.0 * r + r2) * e,
            (49.0 / 60.0) * (1.0 + r) * e,
        )
    raise ValueError(kind)


def assemble_joint_eg(
    positions: np.ndarray,
    kind: str,
    sf2: float,
    ell: float,
    use_chart: bool = True,
    scale_normalize: bool = True,
    residual_sf2: float = 0.0,
    residual_ell: float = 1.0,
) -> np.ndarray:
    """Assemble exact joint [E; G] covariance matrix in Observation order."""
    n_pts, dim = positions.shape
    n_ch = 1 + dim
    K = np.zeros((n_ch * n_pts, n_ch * n_pts), dtype=float)

    if use_chart:
        zs, js = [], []
        for i in range(n_pts):
            z, j = morse_pair_chart(positions[i])
            zs.append(z)
            js.append(j)
        if scale_normalize:
            rank = len(zs[0])
            s = float(np.sqrt(np.sum(js[0] ** 2) / max(1, rank)))
            if s < 1e-12:
                s = 1.0
        else:
            s = 1.0
        zs = [z / s for z in zs]
        js = [j / s for j in js]
    else:
        zs = [positions[i] for i in range(n_pts)]
        js = [np.eye(dim) for _ in range(n_pts)]

    inv_l2 = 1.0 / (ell * ell)
    inv_lp2 = 1.0 / (residual_ell * residual_ell)

    for i in range(n_pts):
        for j in range(i, n_pts):
            delta = zs[i] - zs[j]
            q = inv_l2 * float(np.dot(delta, delta))
            rho, d1, d2 = radial_jets(q, sf2, kind)

            # EE
            ee = rho
            # EG (1 x dim): -2 a d1 * (J_j^T delta)^T
            dL = js[i].T @ delta
            dR = js[j].T @ delta
            eg = -2.0 * inv_l2 * d1 * dR
            ge = 2.0 * inv_l2 * d1 * dL
            gg = -4.0 * (inv_l2 ** 2) * d2 * np.outer(dL, dR) - 2.0 * inv_l2 * d1 * (js[i].T @ js[j])

            if residual_sf2 > 0.0:
                dx = positions[i] - positions[j]
                q_iso = inv_lp2 * float(np.dot(dx, dx))
                irho, id1, id2 = radial_jets(q_iso, residual_sf2, "matern52")
                ee += irho
                eg = eg + (-2.0 * inv_lp2 * id1 * dx)
                ge = ge + (2.0 * inv_lp2 * id1 * dx)
                gg = gg + (-4.0 * (inv_lp2 ** 2) * id2 * np.outer(dx, dx) - 2.0 * inv_lp2 * id1 * np.eye(dim))

            K[i, j] = ee
            K[j, i] = ee
            for d in range(dim):
                K[i, (1 + d) * n_pts + j] = eg[d]
                K[(1 + d) * n_pts + j, i] = eg[d]
                K[(1 + d) * n_pts + i, j] = ge[d]
                K[j, (1 + d) * n_pts + i] = ge[d]
            for d1_i in range(dim):
                for d2_i in range(dim):
                    val = gg[d1_i, d2_i]
                    K[(1 + d1_i) * n_pts + i, (1 + d2_i) * n_pts + j] = val
                    K[(1 + d2_i) * n_pts + j, (1 + d1_i) * n_pts + i] = val
    return K


def rff_matrix(
    positions: np.ndarray,
    kind: str,
    sf2: float,
    ell: float,
    residual_sf2: float,
    residual_ell: float,
    n_features: int,
    seed: int = 42,
) -> np.ndarray:
    """Exact-gradient Bochner Student-t Random Fourier Feature matrix Psi."""
    n_pts, dim = positions.shape
    zs, js = [], []
    for i in range(n_pts):
        z, j = morse_pair_chart(positions[i])
        zs.append(z)
        js.append(j)
    rank = len(zs[0])
    s = float(np.sqrt(np.sum(js[0] ** 2) / max(1, rank)))
    zs = [z / s for z in zs]
    js = [j / s for j in js]

    rng = np.random.default_rng(seed)
    nu = 2.5 if kind == "matern52" else 3.5
    cols = 2 * n_features if residual_sf2 > 0.0 else n_features
    psi = np.zeros(((1 + dim) * n_pts, cols), dtype=float)

    u = np.maximum(1e-12, rng.gamma(shape=nu, scale=1.0, size=n_features))
    scales = (np.sqrt(nu) / ell) / np.sqrt(u)
    omegas = rng.normal(size=(n_features, rank)) * scales[:, None]
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_features)
    amp = np.sqrt(2.0 * sf2 / n_features)

    for i in range(n_pts):
        arg = omegas @ zs[i] + phases
        psi[i, :n_features] = amp * np.cos(arg)
        gcoeff = -amp * np.sin(arg)
        jto = js[i].T @ omegas.T  # (dim, n_features)
        for d in range(dim):
            psi[(1 + d) * n_pts + i, :n_features] = gcoeff * jto[d]

    if residual_sf2 > 0.0:
        u2 = np.maximum(1e-12, rng.gamma(shape=2.5, scale=1.0, size=n_features))
        s2 = (np.sqrt(2.5) / residual_ell) / np.sqrt(u2)
        om2 = rng.normal(size=(n_features, dim)) * s2[:, None]
        ph2 = rng.uniform(0.0, 2.0 * np.pi, size=n_features)
        amp2 = np.sqrt(2.0 * residual_sf2 / n_features)
        for i in range(n_pts):
            arg2 = om2 @ positions[i] + ph2
            psi[i, n_features:] = amp2 * np.cos(arg2)
            gc2 = -amp2 * np.sin(arg2)
            for d in range(dim):
                psi[(1 + d) * n_pts + i, n_features:] = gc2 * om2[:, d]
    return psi


def eval_loo(K: np.ndarray, energies: np.ndarray, grads: np.ndarray, noise_e: float = 1e-6, noise_g: float = 1e-4) -> dict:
    """Exact leave-one-geometry-out GP prediction on joint [E; G] observations."""
    n_pts, dim = grads.shape
    y = np.concatenate([energies - energies[0], grads.T.reshape(-1)])
    diag_noise = np.concatenate([np.full(n_pts, noise_e), np.full(n_pts * dim, noise_g)])
    K_reg = K + np.diag(diag_noise)

    evals_raw = np.linalg.eigvalsh(K)
    lam_min_raw = float(evals_raw[0])
    lam_max_raw = float(evals_raw[-1])
    pos_eigs = evals_raw[evals_raw > 1e-12]
    rank_eff = int(len(pos_eigs))
    kappa_reg = float(np.linalg.cond(K_reg))

    # Leave-one-geometry-out (interior images 1..n_pts-2)
    e_errs, f_errs = [], []
    for hold in range(1, n_pts - 1):
        test_idx = [hold] + [(1 + d) * n_pts + hold for d in range(dim)]
        train_idx = [k for k in range(len(y)) if k not in set(test_idx)]
        K_tt = K_reg[np.ix_(train_idx, train_idx)]
        K_st = K[np.ix_(test_idx, train_idx)]
        alpha = np.linalg.solve(K_tt, y[train_idx])
        pred = K_st @ alpha
        e_errs.append(abs(pred[0] - y[test_idx[0]]))
        f_errs.append(float(np.mean(np.abs(pred[1:] - y[test_idx[1:]]))))

    return {
        "lam_min_raw": lam_min_raw,
        "lam_max_raw": lam_max_raw,
        "rank_eff": rank_eff,
        "total_dim": int(len(y)),
        "kappa_reg": kappa_reg,
        "loo_e_mae_meV": 1000.0 * float(np.mean(e_errs)),
        "loo_f_mae_eV_A": float(np.mean(f_errs)),
    }


def _run_benchmarks(paths_dir: Path, csv_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    systems = [
        ("uma_17_claisen", paths_dir / "uma_17_claisen_soap_lbfgs_idpp.con"),
        ("uma_09_parentdielsalder", paths_dir / "uma_09_parentdielsalder_soap_lbfgs_idpp.con"),
    ]

    variants = [
        ("cart_matern52", "Cartesian Matérn-5/2", "matern52", False, False, 0.0),
        ("se_pullback_raw", "SE Pullback (unreg.)", "se", True, True, 0.0),
        ("matern52_pullback_raw", "Matérn-5/2 Pullback (unreg.)", "matern52", True, True, 0.0),
        ("matern52_spectral", "Spectral Matérn-5/2 + $\\sigma_\\perp^2$", "matern52", True, True, 0.05),
        ("matern72_spectral", "Spectral Matérn-7/2 + $\\sigma_\\perp^2$", "matern72", True, True, 0.05),
    ]

    rows = []
    for sys_name, con_path in systems:
        frames = read_con_frames(con_path)
        pos = np.array([f["pos"] for f in frames])
        grads = np.array([f["grad"] for f in frames])
        energies = np.array([f["energy"] for f in frames])

        for vkey, vlabel, kkind, use_chart, scale_norm, res_sf2 in variants:
            best = None
            best_ell = 1.0
            for ell in (0.6, 1.0, 1.6, 2.5, 4.0):
                K = assemble_joint_eg(
                    pos, kkind, sf2=2.0, ell=ell,
                    use_chart=use_chart, scale_normalize=scale_norm,
                    residual_sf2=res_sf2, residual_ell=1.5,
                )
                res = eval_loo(K, energies, grads)
                if best is None or res["loo_f_mae_eV_A"] < best["loo_f_mae_eV_A"]:
                    best = res
                    best_ell = ell
            rows.append({
                "system": sys_name,
                "variant": vkey,
                "label": vlabel,
                "best_ell": best_ell,
                **best,
            })
            print(f"[{sys_name} {vkey:22s}] ell={best_ell:.1f} kappa={best['kappa_reg']:.2e} "
                  f"rank={best['rank_eff']}/{best['total_dim']} LOO_E={best['loo_e_mae_meV']:.1f} meV "
                  f"LOO_F={best['loo_f_mae_eV_A']:.4f} eV/A")

    df = pd.DataFrame(rows)
    df.to_csv(csv_dir / "spectral_kernel_bench.csv", index=False)

    cl_frames = read_con_frames(systems[0][1])
    cl_pos = np.array([f["pos"] for f in cl_frames[:4]])
    rff_rows = []
    for kind in ("matern52", "matern72"):
        K_ex = assemble_joint_eg(
            cl_pos, kind, sf2=2.0, ell=1.6, use_chart=True,
            scale_normalize=True, residual_sf2=0.05, residual_ell=1.5,
        )
        k_norm = float(np.linalg.norm(K_ex))
        for m in (64, 128, 256, 512, 1024, 2048, 4096):
            errs = []
            for seed in (11, 29, 47):
                psi = rff_matrix(cl_pos, kind, 2.0, 1.6, 0.05, 1.5, m, seed=seed)
                errs.append(float(np.linalg.norm(psi @ psi.T - K_ex) / k_norm))
            rff_rows.append({
                "smoothness": kind,
                "n_features": m,
                "rel_frob_err_mean": float(np.mean(errs)),
                "rel_frob_err_std": float(np.std(errs)),
            })
    rdf = pd.DataFrame(rff_rows)
    rdf.to_csv(csv_dir / "spectral_kernel_rff.csv", index=False)
    return df, rdf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    paths_dir = args.results / "paths"
    csv_dir = args.results / "csv"
    fig_dir = args.results / "figures"

    if args.plot_only:
        df = pd.read_csv(csv_dir / "spectral_kernel_bench.csv")
        rdf = pd.read_csv(csv_dir / "spectral_kernel_rff.csv")
    else:
        df, rdf = _run_benchmarks(paths_dir, csv_dir)

    # Plot 3-panel Nature Computational Science figure
    apply_style(NAT_COMP_SCI)
    fig, axes = journal_figure(NAT_COMP_SCI, "double", nrows=1, ncols=3, height=cm(6.6))

    # Panel a: LOO Force MAE across kernels on Claisen & Diels-Alder
    ax = axes[0]
    order = ["cart_matern52", "se_pullback_raw", "matern52_pullback_raw", "matern52_spectral", "matern72_spectral"]
    short = ["Cart.\nMat-5/2", "SE\nPullback", "Mat-5/2\n(unreg.)", "Spectral\nMat-5/2", "Spectral\nMat-7/2"]
    x = np.arange(len(order))
    w = 0.36
    cl_f = [float(df[(df["system"] == "uma_17_claisen") & (df["variant"] == k)]["loo_f_mae_eV_A"].iloc[0]) for k in order]
    da_f = [float(df[(df["system"] == "uma_09_parentdielsalder") & (df["variant"] == k)]["loo_f_mae_eV_A"].iloc[0]) for k in order]
    ax.bar(x - w / 2, cl_f, w, color=TEAL, label="Claisen (14 at.)")
    ax.bar(x + w / 2, da_f, w, color=COPPER, label="Diels–Alder (16 at.)")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=5.3)
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))
    ax.set_ylabel(r"LOO force MAE (eV $\mathrm{\AA}^{-1}$)")
    ax.set_title("Leave-one-image-out force error")
    ax.legend(frameon=False, fontsize=5.6)

    # Panel b: Joint [E; G] Gram condition number & effective rank restoration
    ax = axes[1]
    cl_k = [float(df[(df["system"] == "uma_17_claisen") & (df["variant"] == k)]["kappa_reg"].iloc[0]) for k in order]
    da_k = [float(df[(df["system"] == "uma_09_parentdielsalder") & (df["variant"] == k)]["kappa_reg"].iloc[0]) for k in order]
    ax.bar(x - w / 2, cl_k, w, color=TEAL, label="Claisen")
    ax.bar(x + w / 2, da_k, w, color=COPPER, label="Diels–Alder")
    ax.set_yscale("log")
    ax.set_ylim(4e2, 6e8)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=5.3)
    ax.set_ylabel(r"Joint $[E; G]$ condition $\kappa(K)$")
    ax.set_title("Gram conditioning & nullspace fill")
    for idx_v, k in enumerate(order):
        r_eff = int(df[(df["system"] == "uma_17_claisen") & (df["variant"] == k)]["rank_eff"].iloc[0])
        tot = int(df[(df["system"] == "uma_17_claisen") & (df["variant"] == k)]["total_dim"].iloc[0])
        y_top = max(cl_k[idx_v], da_k[idx_v])
        if r_eff < tot:
            ax.annotate(f"def. {tot - r_eff}", (idx_v, y_top),
                        xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=5.0, color=CORAL, fontweight="bold")
        else:
            ax.annotate("full", (idx_v, y_top),
                        xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=5.0, color=TEAL, fontweight="bold")

    # Panel c: Bochner Student-t Random Fourier Feature O(M^{-1/2}) convergence
    ax = axes[2]
    for kind, col, lbl, mk in (("matern52", TEAL, r"Bochner Matérn-5/2 ($\nu=5/2$)", "o"),
                               ("matern72", INDIGO, r"Bochner Matérn-7/2 ($\nu=7/2$)", "s")):
        sub = rdf[rdf["smoothness"] == kind]
        ax.errorbar(
            sub["n_features"], sub["rel_frob_err_mean"], yerr=sub["rel_frob_err_std"],
            color=col, marker=mk, markersize=4.0, linewidth=1.4, capsize=2.0, label=lbl,
        )
    ms = np.array([64.0, 4096.0])
    ref0 = float(rdf[(rdf["smoothness"] == "matern52") & (rdf["n_features"] == 64)]["rel_frob_err_mean"].iloc[0])
    ax.plot(ms, ref0 * np.sqrt(64.0 / ms), linestyle="--", color=SLATE, linewidth=0.9, label=r"$O(M^{-1/2})$ slope")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Spectral features $M$")
    ax.set_ylabel(r"$\|\Psi\Psi^\top - K_{EG}\|_F / \|K_{EG}\|_F$")
    ax.set_title("Exact-gradient Bochner RFF")
    ax.legend(frameon=False, fontsize=5.3, loc="lower left")

    label_panels(list(axes), journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, fig_dir / "fig_spectral_kernel.pdf")
    plt.close(fig)
    print("Saved", fig_dir / "fig_spectral_kernel.pdf")


if __name__ == "__main__":
    main()
