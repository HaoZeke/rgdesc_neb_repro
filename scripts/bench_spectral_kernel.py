#!/usr/bin/env python3
"""
Benchmark SpectralMaternPullbackKernel (Bochner Student-t Matérn-5/2 & 7/2
descriptor-Jacobian pullback + anchor Frobenius scale normalization +
nullspace-completing isotropic Matérn-5/2 residual + exact-gradient RFF)
against Squared-Exponential Pullback and Cartesian Matérn-5/2 on REAL
UMA-S-1.1 Claisen (14 atoms) and Diels-Alder (16 atoms) reaction bands.

Zero magic numbers:
  - Morse inverse length scale alpha = 1 / r_nn is derived directly from the
    anchor configuration's mean nearest-neighbor interatomic spacing r_nn.
  - Anchor chart scale s_Phi = sqrt(||J(x_0)||_F^2 / rank(J)) is computed from
    the anchor Jacobian.
  - All hyperparameters (log sigma_f^2, log ell, and for spectral variants
    log sigma_perp^2, log ell_perp) are learned identically across every kernel
    by exact analytical-gradient L-BFGS-B minimization of the joint [E; G]
    negative log marginal likelihood (NLML; Rasmussen & Williams Eq. 5.9).
  - For nullspace-completing variants, sigma_perp^2 is initialized from the
    closed-form Oracle Approximating Shrinkage (OAS) ratio of the anchor
    Jacobian and bounded below only by machine-precision noise scale.

Outputs:
  results/csv/spectral_kernel_bench.csv
  results/csv/spectral_kernel_rff.csv
  results/figures/fig_spectral_kernel.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from chemparseplot.plot.journal import (
    apply_style,
    cm,
    journal_figure,
    label_panels,
    save_figure,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_advanced_figures import NAT_COMP_SCI, _read_con

TEAL = "#1B7878"
CORAL = "#C85A32"
INDIGO = "#2E4057"
COPPER = "#B86B27"
SLATE = "#5C6B73"
EPS = float(np.finfo(np.float64).eps)


def read_con_frames(path: Path) -> list[dict]:
    frames = []
    for fr in _read_con(path):
        frames.append(
            {
                "pos": fr["positions"].reshape(-1),
                "grad": -fr["forces"].reshape(-1),
                "energy": float(fr["energy"]),
                "n_atoms": len(fr["atoms"]),
            }
        )
    return frames


def mean_nearest_neighbor_distance(x: np.ndarray) -> float:
    """Physical geometric bond scale r_nn from atomic coordinates (no magic constants)."""
    r = x.reshape(-1, 3)
    n = len(r)
    if n < 2:
        return 1.0
    diff = r[:, None, :] - r[None, :, :]
    d = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(d, np.inf)
    nn = np.min(d, axis=1)
    finite = nn[np.isfinite(nn) & (nn > EPS)]
    return float(np.mean(finite)) if len(finite) else 1.0


def morse_pair_chart(
    x: np.ndarray, alpha: float, pairs: list[tuple[int, int]] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Differentiable E(3)-invariant Morse-pair descriptor chart Phi(x) and exact Jacobian J(x).

    `pairs` restricts the chart to a fixed pair list; all pairs by default.
    """
    n = len(x) // 3
    r = x.reshape(n, 3)
    if pairs is None:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    m = len(pairs)
    z = np.empty(m, dtype=float)
    jac = np.zeros((m, 3 * n), dtype=float)
    for idx, (i, j) in enumerate(pairs):
        d = r[i] - r[j]
        dist = float(np.linalg.norm(d))
        val = np.exp(-alpha * dist)
        z[idx] = val
        if dist > EPS:
            g = (-alpha * val / dist) * d
            jac[idx, 3 * i : 3 * i + 3] = g
            jac[idx, 3 * j : 3 * j + 3] = -g
    return z, jac


def oas_shrinkage_from_jacobian(j0: np.ndarray) -> float:
    """Closed-form OAS shrinkage rho in (0, 1] (Chen et al. 2010, Eq. 23)."""
    n_dof = j0.shape[1]
    k_horiz = max(1, n_dof - 6)
    a = j0.T @ j0
    tr_a = float(np.trace(a))
    if tr_a <= EPS:
        return 1.0
    tr_a2 = float(np.sum(a * a))
    row_norms2 = np.sum(j0 * j0, axis=1)
    mean_sv2 = tr_a / k_horiz
    n_act = max(1, int(np.sum(row_norms2 > EPS * mean_sv2)))
    p = float(k_horiz)
    n = float(n_act)
    denom = (n + 1.0 - 2.0 / p) * (tr_a2 - (tr_a * tr_a) / p)
    if denom <= EPS * tr_a * tr_a:
        return 1.0
    numer = (1.0 - 2.0 / p) * tr_a2 + tr_a * tr_a
    return float(np.clip(numer / denom, EPS, 1.0))


def radial_jets(q: float, sf2: float, kind: str) -> tuple[float, float, float, float]:
    """Return (rho(q), rho'(q), rho''(q), q * rho'''(q)) for SE, Matern52, or Matern72."""
    qc = max(0.0, q)
    if kind == "se":
        e = sf2 * np.exp(-0.5 * qc)
        return e, -0.5 * e, 0.25 * e, -0.125 * qc * e
    if kind == "matern52":
        r = np.sqrt(5.0 * qc)
        e = sf2 * np.exp(-r)
        return (
            (1.0 + r + r * r / 3.0) * e,
            -(5.0 / 6.0) * (1.0 + r) * e,
            (25.0 / 12.0) * e,
            -(25.0 / 24.0) * r * e,
        )
    if kind == "matern72":
        r = np.sqrt(7.0 * qc)
        r2 = r * r
        e = sf2 * np.exp(-r)
        return (
            (1.0 + r + 0.4 * r2 + r2 * r / 15.0) * e,
            -(7.0 / 30.0) * (3.0 + 3.0 * r + r2) * e,
            (49.0 / 60.0) * (1.0 + r) * e,
            -(49.0 / 120.0) * r2 * e,
        )
    raise ValueError(kind)


class PrecomputedChartGeometry:
    """Exact precomputed geometric invariants for fast vectorized K & dK/dtheta assembly."""

    def __init__(
        self,
        positions: np.ndarray,
        use_chart: bool,
        scale_normalize: bool,
        pair_cutoff: float | None = None,
    ):
        self.positions = positions
        self.pair_cutoff = pair_cutoff
        self.n_pts, self.dim = positions.shape
        self.use_chart = use_chart
        self.r_nn = mean_nearest_neighbor_distance(positions[0])
        self.alpha = 1.0 / self.r_nn

        if use_chart:
            # A cutoff keeps the pairs within `pair_cutoff` (A) in the anchor
            # frame, a fixed list, so the chart can lose horizontal rank.
            chart_pairs = None
            if pair_cutoff is not None:
                r0 = positions[0].reshape(-1, 3)
                n_at = len(r0)
                chart_pairs = [
                    (i, j)
                    for i in range(n_at)
                    for j in range(i + 1, n_at)
                    if float(np.linalg.norm(r0[i] - r0[j])) <= pair_cutoff
                ]
            zs, js = [], []
            for i in range(self.n_pts):
                z, j = morse_pair_chart(
                    positions[i], alpha=self.alpha, pairs=chart_pairs
                )
                zs.append(z)
                js.append(j)
            self.chart_dim = len(zs[0])
            self.jac_rank = int(np.linalg.matrix_rank(js[0]))
            self.rank = self.chart_dim
            if scale_normalize:
                s = float(np.sqrt(np.sum(js[0] ** 2) / max(1, self.jac_rank)))
                self.chart_scale = s if (s > EPS and np.isfinite(s)) else 1.0
            else:
                self.chart_scale = 1.0
            self.zs = [z / self.chart_scale for z in zs]
            self.js = [j / self.chart_scale for j in js]
            self.oas_rho = oas_shrinkage_from_jacobian(self.js[0])
        else:
            self.chart_dim = self.dim
            self.jac_rank = self.dim
            self.rank = self.dim
            self.chart_scale = 1.0
            self.zs = [positions[i] for i in range(self.n_pts)]
            self.js = [np.eye(self.dim) for _ in range(self.n_pts)]
            self.oas_rho = 0.0

        # Precompute exact pair invariants (independent of all kernel hyperparameters)
        self.pairs: list[
            tuple[
                int, int, float, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray
            ]
        ] = []
        z_dists = []
        x_dists = []
        for i in range(self.n_pts):
            for j in range(i, self.n_pts):
                delta = self.zs[i] - self.zs[j]
                d2_z = float(np.dot(delta, delta))
                dL = self.js[i].T @ delta
                dR = self.js[j].T @ delta
                gram = self.js[i].T @ self.js[j]
                dx = positions[i] - positions[j]
                d2_x = float(np.dot(dx, dx))
                self.pairs.append((i, j, d2_z, dL, dR, gram, d2_x, dx))
                if j > i:
                    if d2_z > 0.0:
                        z_dists.append(np.sqrt(d2_z))
                    if d2_x > 0.0:
                        x_dists.append(np.sqrt(d2_x))
        self.median_z_dist = float(np.median(z_dists)) if z_dists else 1.0
        self.median_x_dist = float(np.median(x_dists)) if x_dists else 1.0
        self.max_x_dist = float(np.max(x_dists)) if x_dists else 1.0
        self._eye_dim = np.eye(self.dim)

    def _scatter_sym(
        self,
        out: np.ndarray,
        i: int,
        j: int,
        ee: float,
        eg: np.ndarray,
        ge: np.ndarray,
        gg: np.ndarray,
    ) -> None:
        n = self.n_pts
        out[i, j] = ee
        out[j, i] = ee
        si = slice(n + i, None, n)
        sj = slice(n + j, None, n)
        out[i, sj] = eg
        out[sj, i] = eg
        out[si, j] = ge
        out[j, si] = ge
        out[si, sj] = gg
        if i != j:
            out[sj, si] = gg.T

    def assemble_with_derivatives(
        self,
        kind: str,
        sf2: float,
        ell: float,
        residual_sf2: float = 0.0,
        residual_ell: float = 1.0,
        with_residual_derivs: bool = False,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Assemble exact K and analytical log-hyperparameter derivatives."""
        n = self.n_pts
        tot = (1 + self.dim) * n
        K = np.zeros((tot, tot), dtype=float)
        dK_sf2 = np.zeros((tot, tot), dtype=float)
        dK_ell = np.zeros((tot, tot), dtype=float)
        dK_rsf2 = np.zeros((tot, tot), dtype=float) if with_residual_derivs else None
        dK_rell = np.zeros((tot, tot), dtype=float) if with_residual_derivs else None

        inv_l2 = 1.0 / (ell * ell)
        inv_lp2 = 1.0 / (residual_ell * residual_ell)
        eye = self._eye_dim

        for i, j, d2_z, dL, dR, gram, d2_x, dx in self.pairs:
            q = inv_l2 * d2_z
            rho, d1, d2, qd3 = radial_jets(q, sf2, kind)
            outer_lr = np.outer(dL, dR)

            ee_p = rho
            eg_p = -2.0 * inv_l2 * d1 * dR
            ge_p = 2.0 * inv_l2 * d1 * dL
            gg_p = -4.0 * (inv_l2**2) * d2 * outer_lr - 2.0 * inv_l2 * d1 * gram

            self._scatter_sym(dK_sf2, i, j, ee_p, eg_p, ge_p, gg_p)

            c1 = d1 + q * d2
            ee_l = -2.0 * q * d1
            eg_l = 4.0 * inv_l2 * c1 * dR
            ge_l = -4.0 * inv_l2 * c1 * dL
            gg_l = (
                8.0 * (inv_l2**2) * (2.0 * d2 + qd3) * outer_lr
                + 4.0 * inv_l2 * c1 * gram
            )
            self._scatter_sym(dK_ell, i, j, ee_l, eg_l, ge_l, gg_l)

            ee = ee_p
            eg = eg_p
            ge = ge_p
            gg = gg_p

            if residual_sf2 > 0.0:
                q_iso = inv_lp2 * d2_x
                irho, id1, id2, iqd3 = radial_jets(q_iso, residual_sf2, "matern52")
                outer_x = np.outer(dx, dx)
                ee_r = irho
                eg_r = -2.0 * inv_lp2 * id1 * dx
                ge_r = 2.0 * inv_lp2 * id1 * dx
                gg_r = -4.0 * (inv_lp2**2) * id2 * outer_x - 2.0 * inv_lp2 * id1 * eye

                ee = ee + ee_r
                eg = eg + eg_r
                ge = ge + ge_r
                gg = gg + gg_r

                if with_residual_derivs:
                    assert dK_rsf2 is not None and dK_rell is not None
                    self._scatter_sym(dK_rsf2, i, j, ee_r, eg_r, ge_r, gg_r)
                    ic1 = id1 + q_iso * id2
                    ee_rl = -2.0 * q_iso * id1
                    eg_rl = 4.0 * inv_lp2 * ic1 * dx
                    ge_rl = -4.0 * inv_lp2 * ic1 * dx
                    gg_rl = (
                        8.0 * (inv_lp2**2) * (2.0 * id2 + iqd3) * outer_x
                        + 4.0 * inv_lp2 * ic1 * eye
                    )
                    self._scatter_sym(dK_rell, i, j, ee_rl, eg_rl, ge_rl, gg_rl)

            self._scatter_sym(K, i, j, ee, eg, ge, gg)

        derivs = [dK_sf2, dK_ell]
        if with_residual_derivs:
            assert dK_rsf2 is not None and dK_rell is not None
            derivs.extend([dK_rsf2, dK_rell])
        return K, derivs


# Extra starting length scales, as log offsets from the median chart
# distance: x1/16, x1/4, x1, x4, x16. Two starts near the median alone left
# pullback fits on rank-deficient charts at their starting point.
ELL_START_OFFSETS = tuple(np.log(f) for f in (1 / 16, 1 / 4, 1.0, 4.0, 16.0))


def fit_nlml_hyperparameters(
    geom: PrecomputedChartGeometry,
    kind: str,
    energies: np.ndarray,
    grads: np.ndarray,
    with_residual: bool,
    noise_e: float,
    noise_g: float,
    lam_max_ref: float | None = None,
    warm_start: tuple[float, float] | None = None,
) -> dict:
    """
    Exact analytical-gradient L-BFGS-B minimization of joint [E; G] NLML
    (Rasmussen & Williams Eq. 5.9) with zero hardcoded hyperparameters.
    """
    n_pts, dim = grads.shape
    y = np.concatenate([energies - energies[0], grads.T.reshape(-1)])
    diag_noise = np.concatenate(
        [np.full(n_pts, noise_e), np.full(n_pts * dim, noise_g)]
    )
    n_obs = len(y)
    # Data-derived energy variance anchor
    e_centered = energies - np.mean(energies)
    var_y = max(float(np.var(e_centered)), float(np.mean(grads**2)), EPS)
    log_var_y = np.log(var_y)
    log_ell0 = np.log(max(geom.median_z_dist, EPS))
    log_rell0 = np.log(max(geom.median_x_dist, EPS))

    # Machine-safe log-parameter bounds derived solely from data scales and IEEE-754 eps
    half_log_eps = 0.5 * np.log(EPS)  # ~ -18.02
    sf2_bounds = (log_var_y + half_log_eps, log_var_y - half_log_eps)
    ell_bounds = (log_ell0 + 0.25 * half_log_eps, log_ell0 - 0.25 * half_log_eps)

    lam_max_grad = 0.0
    if with_residual:
        # OAS-derived initial residual variance unifying Riemannian OAS & spectral GP
        c_nu = 5.0 / 3.0 if kind == "matern52" else 7.0 / 5.0
        rho = geom.oas_rho
        lam_ratio = (rho / max(1.0 - rho, EPS)) if rho < 1.0 - EPS else 1.0
        mean_sv2 = float(np.sum(geom.js[0] ** 2)) / max(1, geom.jac_rank)
        sf2_res0 = max(
            noise_g,
            (3.0 * c_nu / 5.0)
            * var_y
            * lam_ratio
            * mean_sv2
            * ((geom.median_x_dist / max(geom.median_z_dist, EPS)) ** 2),
        )
        # Dimensionally consistent full-rank domain for the local Cartesian residual:
        #   ell_perp in [r_nn, D_x] (bond scale to configuration-ensemble diameter),
        #   (5/3) * sigma_perp^2 / ell_perp^2 >= n_obs * sqrt(eps) * lam_max_grad
        #   => sigma_perp^2 >= (3/5) * n_obs * sqrt(eps) * lam_max_grad * D_x^2
        # where lam_max_grad [eV^2 / A^2] is the top eigenvalue of the unregularized
        # pullback gradient block, so both sides have units eV^2.
        if lam_max_ref is not None and lam_max_ref > EPS and np.isfinite(lam_max_ref):
            lam_max_grad = float(lam_max_ref)
        else:
            sv_max2 = float(np.linalg.eigvalsh(geom.js[0].T @ geom.js[0])[-1])
            lam_max_grad = max(
                c_nu * var_y / max(geom.median_z_dist**2, EPS) * sv_max2,
                EPS,
            )
        rell_min = max(geom.r_nn, EPS)
        rell_max = max(geom.max_x_dist, rell_min * (1.0 + np.sqrt(EPS)))
        res_sf2_floor = np.log(
            max(0.6 * float(n_obs) * np.sqrt(EPS) * lam_max_grad * (rell_max**2), EPS)
        )
        bounds = [
            sf2_bounds,
            ell_bounds,
            (res_sf2_floor, log_var_y - half_log_eps),
            (np.log(rell_min), np.log(rell_max)),
        ]
        starts = [
            np.array([log_var_y, log_ell0, np.log(sf2_res0), log_rell0], dtype=float),
            np.array(
                [
                    log_var_y,
                    log_ell0 + np.log(2.0),
                    res_sf2_floor + np.log(2.0),
                    log_rell0,
                ],
                dtype=float,
            ),
        ]
        starts += [
            np.array(
                [log_var_y, log_ell0 + m, res_sf2_floor + np.log(2.0), log_rell0],
                dtype=float,
            )
            for m in ELL_START_OFFSETS
        ]
        if warm_start is not None:
            # The residual model contains the unregularized pullback as its
            # sigma_perp^2 -> 0 limit, so start it at that model's optimum with
            # the residual on its floor: the fit can then never end at a worse
            # NLML than the nested model (fixed starts alone reached a distant
            # local optimum on one Diels-Alder fold).
            starts.append(
                np.array(
                    [
                        np.log(warm_start[0]),
                        np.log(warm_start[1]),
                        res_sf2_floor,
                        log_rell0,
                    ],
                    dtype=float,
                )
            )
    else:
        bounds = [sf2_bounds, ell_bounds]
        starts = [
            np.array([log_var_y, log_ell0], dtype=float),
            np.array([log_var_y, log_ell0 + np.log(2.0)], dtype=float),
        ]
        starts += [
            np.array([log_var_y, log_ell0 + m], dtype=float) for m in ELL_START_OFFSETS
        ]

    def nlml_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        sf2 = float(np.exp(theta[0]))
        ell = float(np.exp(theta[1]))
        if with_residual:
            rsf2 = float(np.exp(theta[2]))
            rell = float(np.exp(theta[3]))
        else:
            rsf2 = 0.0
            rell = 1.0
        K, derivs = geom.assemble_with_derivatives(
            kind, sf2, ell, rsf2, rell, with_residual_derivs=with_residual
        )
        K_reg = K + np.diag(diag_noise)
        try:
            c, lower = cho_factor(K_reg, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e30, np.zeros_like(theta)
        alpha = cho_solve((c, lower), y, check_finite=False)
        logdet = 2.0 * float(np.sum(np.log(np.diag(c))))
        nlml = (
            0.5 * float(np.dot(y, alpha))
            + 0.5 * logdet
            + 0.5 * n_obs * np.log(2.0 * np.pi)
        )
        K_inv = cho_solve((c, lower), np.eye(n_obs), check_finite=False)
        W = K_inv - np.outer(alpha, alpha)
        grad = np.array([0.5 * float(np.sum(W * dK)) for dK in derivs], dtype=float)
        if not np.isfinite(nlml) or not np.all(np.isfinite(grad)):
            return 1e30, np.zeros_like(theta)
        return nlml, grad

    best_res = None
    for x0 in starts:
        x0_clipped = np.array(
            [np.clip(x0[k], bounds[k][0], bounds[k][1]) for k in range(len(x0))],
            dtype=float,
        )
        res = minimize(
            nlml_and_grad,
            x0_clipped,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 80},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    assert best_res is not None
    theta_opt = best_res.x
    # Which parameters ended within 1e-6 (log units) of a bound.
    at_bound = [
        name
        for name, v, (lo, hi) in zip(
            ("sf2", "ell", "residual_sf2", "residual_ell"), theta_opt, bounds
        )
        if v - lo < 1e-6 or hi - v < 1e-6
    ]
    sf2_opt = float(np.exp(theta_opt[0]))
    ell_opt = float(np.exp(theta_opt[1]))
    rsf2_opt = float(np.exp(theta_opt[2])) if with_residual else 0.0
    rell_opt = float(np.exp(theta_opt[3])) if with_residual else 1.0
    K_opt, _ = geom.assemble_with_derivatives(
        kind, sf2_opt, ell_opt, rsf2_opt, rell_opt, with_residual_derivs=False
    )
    return {
        "K": K_opt,
        "nlml": float(best_res.fun),
        "sf2": sf2_opt,
        "ell": ell_opt,
        "residual_sf2": rsf2_opt,
        "residual_ell": rell_opt,
        "lam_max_grad": float(lam_max_grad),
        "residual_sf2_floor": float(np.exp(res_sf2_floor)) if with_residual else 0.0,
        "opt_success": bool(best_res.success),
        "opt_nit": int(best_res.nit),
        "at_bound": "+".join(at_bound),
    }


def rff_matrix(
    geom: PrecomputedChartGeometry,
    kind: str,
    sf2: float,
    ell: float,
    residual_sf2: float,
    residual_ell: float,
    n_features: int,
    seed: int = 42,
) -> np.ndarray:
    """Exact-gradient Bochner Student-t Random Fourier Feature matrix Psi."""
    n_pts, dim = geom.n_pts, geom.dim
    rank = geom.rank
    rng = np.random.default_rng(seed)
    nu = 2.5 if kind == "matern52" else 3.5
    cols = 2 * n_features if residual_sf2 > 0.0 else n_features
    psi = np.zeros(((1 + dim) * n_pts, cols), dtype=float)

    u = np.maximum(EPS, rng.gamma(shape=nu, scale=1.0, size=n_features))
    scales = (np.sqrt(nu) / ell) / np.sqrt(u)
    omegas = rng.normal(size=(n_features, rank)) * scales[:, None]
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_features)
    amp = np.sqrt(2.0 * sf2 / n_features)

    for i in range(n_pts):
        arg = omegas @ geom.zs[i] + phases
        psi[i, :n_features] = amp * np.cos(arg)
        gcoeff = -amp * np.sin(arg)
        jto = geom.js[i].T @ omegas.T
        for d in range(dim):
            psi[(1 + d) * n_pts + i, :n_features] = gcoeff * jto[d]

    if residual_sf2 > 0.0:
        u2 = np.maximum(EPS, rng.gamma(shape=2.5, scale=1.0, size=n_features))
        s2 = (np.sqrt(2.5) / residual_ell) / np.sqrt(u2)
        om2 = rng.normal(size=(n_features, dim)) * s2[:, None]
        ph2 = rng.uniform(0.0, 2.0 * np.pi, size=n_features)
        amp2 = np.sqrt(2.0 * residual_sf2 / n_features)
        for i in range(n_pts):
            arg2 = om2 @ geom.positions[i] + ph2
            psi[i, n_features:] = amp2 * np.cos(arg2)
            gc2 = -amp2 * np.sin(arg2)
            for d in range(dim):
                psi[(1 + d) * n_pts + i, n_features:] = gc2 * om2[:, d]
    return psi


def eval_spectral_diagnostics(
    K: np.ndarray,
    energies: np.ndarray,
    grads: np.ndarray,
    noise_e: float,
    noise_g: float,
) -> dict:
    """Compute both regularized (K_reg) and unjittered (K) spectral diagnostics."""
    n_pts, dim = grads.shape
    n_obs = n_pts * (1 + dim)
    diag_noise = np.concatenate(
        [np.full(n_pts, noise_e), np.full(n_pts * dim, noise_g)]
    )
    K_reg = K + np.diag(diag_noise)

    evals_raw = np.linalg.eigvalsh(K)
    lam_min_raw = float(evals_raw[0])
    lam_max_raw = float(evals_raw[-1])
    tol_rank = float(n_obs) * EPS * max(lam_max_raw, 1.0)
    rank_eff = int(np.sum(evals_raw > tol_rank))
    kappa_reg = float(np.linalg.cond(K_reg))
    kappa_raw = (
        float(lam_max_raw / lam_min_raw) if lam_min_raw > tol_rank else float("inf")
    )
    grad_block = K[n_pts:, n_pts:]
    lam_max_grad = float(np.linalg.eigvalsh(grad_block)[-1])

    return {
        "lam_min_raw": lam_min_raw,
        "lam_max_raw": lam_max_raw,
        "lam_max_grad": lam_max_grad,
        "rank_eff": rank_eff,
        "total_dim": int(n_obs),
        "kappa_reg": kappa_reg,
        "kappa_raw": kappa_raw,
        "noise_e": float(noise_e),
        "noise_g": float(noise_g),
    }


def eval_nested_loo(
    full_geom: PrecomputedChartGeometry,
    pos: np.ndarray,
    energies: np.ndarray,
    grads: np.ndarray,
    kkind: str,
    use_chart: bool,
    scale_norm: bool,
    with_res: bool,
    noise_e: float,
    noise_g: float,
    fold_geom_cache: dict[tuple[bool, bool, int], PrecomputedChartGeometry],
    fold_lam_cache: dict[tuple[str, int], float],
    fold_warm_cache: dict[tuple[str, int], tuple[float, float]],
) -> dict:
    """True nested leave-one-geometry-out GP prediction on joint [E; G] observations.

    For each held-out interior image `hold in 1..n_pts-2`, all hyperparameters
    (and the unregularized pullback gradient scale `lam_max_grad`) are fitted
    exclusively on the remaining `n_pts - 1` training geometries so no held-out
    observation leaks into hyperparameter selection. Because anchor frame 0 is
    always in the training split, `r_nn`, `alpha`, `jac_rank`, and `chart_scale`
    are identical between `train_geom` and `full_geom`.
    """
    n_pts, dim = grads.shape
    y = np.concatenate([energies - energies[0], grads.T.reshape(-1)])
    diag_noise = np.concatenate(
        [np.full(n_pts, noise_e), np.full(n_pts * dim, noise_g)]
    )

    e_errs, f_errs = [], []
    for hold in range(1, n_pts - 1):
        train_pts = [k for k in range(n_pts) if k != hold]
        fg_key = (use_chart, scale_norm, hold)
        if fg_key not in fold_geom_cache:
            fold_geom_cache[fg_key] = PrecomputedChartGeometry(
                pos[train_pts], use_chart, scale_norm, pair_cutoff=full_geom.pair_cutoff
            )
        train_geom = fold_geom_cache[fg_key]

        lam_ref = fold_lam_cache.get((kkind, hold)) if with_res else None
        fold_fit = fit_nlml_hyperparameters(
            train_geom,
            kkind,
            energies[train_pts],
            grads[train_pts],
            with_res,
            noise_e=noise_e,
            noise_g=noise_g,
            lam_max_ref=lam_ref,
            warm_start=fold_warm_cache.get((kkind, hold)) if with_res else None,
        )
        if (
            use_chart
            and scale_norm
            and not with_res
            and kkind in ("matern52", "matern72")
        ):
            fold_warm_cache[(kkind, hold)] = (fold_fit["sf2"], fold_fit["ell"])
            n_tr = len(train_pts)
            fold_lam_cache[(kkind, hold)] = float(
                np.linalg.eigvalsh(fold_fit["K"][n_tr:, n_tr:])[-1]
            )

        K_fold, _ = full_geom.assemble_with_derivatives(
            kkind,
            fold_fit["sf2"],
            fold_fit["ell"],
            fold_fit["residual_sf2"],
            fold_fit["residual_ell"],
            with_residual_derivs=False,
        )
        K_fold_reg = K_fold + np.diag(diag_noise)
        test_idx = [hold] + [(1 + d) * n_pts + hold for d in range(dim)]
        test_set = set(test_idx)
        train_idx = [k for k in range(len(y)) if k not in test_set]
        K_tt = K_fold_reg[np.ix_(train_idx, train_idx)]
        K_st = K_fold[np.ix_(test_idx, train_idx)]
        c, lower = cho_factor(K_tt, lower=True, check_finite=False)
        alpha = cho_solve((c, lower), y[train_idx], check_finite=False)
        pred = K_st @ alpha
        e_errs.append(abs(pred[0] - y[test_idx[0]]))
        f_errs.append(float(np.mean(np.abs(pred[1:] - y[test_idx[1:]]))))

    return {
        "loo_e_mae_meV": 1000.0 * float(np.mean(e_errs)),
        "loo_f_mae_eV_A": float(np.mean(f_errs)),
    }


def _run_benchmarks(
    paths_dir: Path, csv_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    systems = [
        ("uma_17_claisen", paths_dir / "uma_17_claisen_soap_lbfgs_idpp.con"),
        (
            "uma_09_parentdielsalder",
            paths_dir / "uma_09_parentdielsalder_soap_lbfgs_idpp.con",
        ),
    ]

    variants = [
        ("cart_matern52", "Cartesian Matérn-5/2", "matern52", False, False, False),
        ("se_pullback_raw", "SE Pullback (unreg.)", "se", True, True, False),
        (
            "matern52_pullback_raw",
            "Matérn-5/2 Pullback (unreg.)",
            "matern52",
            True,
            True,
            False,
        ),
        (
            "matern52_spectral",
            "Spectral Matérn-5/2 + $\\sigma_\\perp^2$",
            "matern52",
            True,
            True,
            True,
        ),
        (
            "matern72_pullback_raw",
            "Matérn-7/2 Pullback (unreg.)",
            "matern72",
            True,
            True,
            False,
        ),
        (
            "matern72_spectral",
            "Spectral Matérn-7/2 + $\\sigma_\\perp^2$",
            "matern72",
            True,
            True,
            True,
        ),
    ]

    # Standard GP observation noise variance matching GPRidge (sigma_E = 1e-3 eV, sigma_G = 1e-2 eV/A)
    noise_e = 1e-6
    noise_g = 1e-4

    rows = []
    fitted_claisen: dict[str, dict] = {}
    for sys_name, con_path in systems:
        frames = read_con_frames(con_path)
        pos = np.array([f["pos"] for f in frames])
        grads = np.array([f["grad"] for f in frames])
        energies = np.array([f["energy"] for f in frames])

        geom_cache: dict[tuple[bool, bool], PrecomputedChartGeometry] = {}
        fold_geom_cache: dict[tuple[bool, bool, int], PrecomputedChartGeometry] = {}
        fold_lam_cache: dict[tuple[str, int], float] = {}
        fold_warm_cache: dict[tuple[str, int], tuple[float, float]] = {}
        full_warm_cache: dict[str, tuple[float, float]] = {}
        full_lam_cache: dict[str, float] = {}

        for vkey, vlabel, kkind, use_chart, scale_norm, with_res in variants:
            gkey = (use_chart, scale_norm)
            if gkey not in geom_cache:
                geom_cache[gkey] = PrecomputedChartGeometry(pos, use_chart, scale_norm)
            geom = geom_cache[gkey]

            lam_ref = full_lam_cache.get(kkind) if with_res else None
            fit = fit_nlml_hyperparameters(
                geom,
                kkind,
                energies,
                grads,
                with_res,
                noise_e=noise_e,
                noise_g=noise_g,
                lam_max_ref=lam_ref,
                warm_start=full_warm_cache.get(kkind) if with_res else None,
            )
            diag = eval_spectral_diagnostics(
                fit["K"], energies, grads, noise_e=noise_e, noise_g=noise_g
            )
            if (
                use_chart
                and scale_norm
                and not with_res
                and kkind in ("matern52", "matern72")
            ):
                full_lam_cache[kkind] = diag["lam_max_grad"]
                full_warm_cache[kkind] = (fit["sf2"], fit["ell"])
            loo = eval_nested_loo(
                geom,
                pos,
                energies,
                grads,
                kkind,
                use_chart,
                scale_norm,
                with_res,
                noise_e=noise_e,
                noise_g=noise_g,
                fold_geom_cache=fold_geom_cache,
                fold_lam_cache=fold_lam_cache,
                fold_warm_cache=fold_warm_cache,
            )
            row = {
                "system": sys_name,
                "variant": vkey,
                "label": vlabel,
                "nlml": fit["nlml"],
                "sf2": fit["sf2"],
                "best_ell": fit["ell"],
                "residual_sf2": fit["residual_sf2"],
                "residual_ell": fit["residual_ell"],
                "opt_success": fit["opt_success"],
                "opt_nit": fit["opt_nit"],
                "at_bound": fit["at_bound"],
                "jac_rank": geom.jac_rank,
                "chart_dim": geom.chart_dim,
                "chart_scale": geom.chart_scale,
                **diag,
                **loo,
            }
            rows.append(row)
            if sys_name == "uma_17_claisen" and with_res:
                fitted_claisen[kkind] = fit
            print(
                f"[{sys_name} {vkey:22s}] NLML={fit['nlml']:7.1f} sf2={fit['sf2']:.2e} "
                f"ell={fit['ell']:.3f} rsf2={fit['residual_sf2']:.2e} rell={fit['residual_ell']:.3f} "
                f"kappa_reg={diag['kappa_reg']:.2e} kappa_raw={diag['kappa_raw']:.2e} "
                f"rank={diag['rank_eff']}/{diag['total_dim']} (jac_rank={geom.jac_rank}) "
                f"nested_LOO_E={loo['loo_e_mae_meV']:.1f} meV nested_LOO_F={loo['loo_f_mae_eV_A']:.4f} eV/A",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(csv_dir / "spectral_kernel_bench.csv", index=False)

    # Exact-gradient Bochner RFF convergence at the NLML-fitted parameters
    cl_frames = read_con_frames(systems[0][1])
    cl_pos = np.array([f["pos"] for f in cl_frames[:4]])
    cl_geom = PrecomputedChartGeometry(cl_pos, use_chart=True, scale_normalize=True)
    rff_rows = []
    for kind in ("matern52", "matern72"):
        fpar = fitted_claisen[kind]
        K_ex, _ = cl_geom.assemble_with_derivatives(
            kind, fpar["sf2"], fpar["ell"], fpar["residual_sf2"], fpar["residual_ell"]
        )
        k_norm = float(np.linalg.norm(K_ex))
        for m in (64, 128, 256, 512, 1024, 2048, 4096):
            errs = []
            for seed in (11, 29, 47):
                psi = rff_matrix(
                    cl_geom,
                    kind,
                    fpar["sf2"],
                    fpar["ell"],
                    fpar["residual_sf2"],
                    fpar["residual_ell"],
                    m,
                    seed=seed,
                )
                errs.append(float(np.linalg.norm(psi @ psi.T - K_ex) / k_norm))
            rff_rows.append(
                {
                    "smoothness": kind,
                    "n_features": m,
                    "rel_frob_err_mean": float(np.mean(errs)),
                    "rel_frob_err_std": float(np.std(errs)),
                }
            )
    rdf = pd.DataFrame(rff_rows)
    rdf.to_csv(csv_dir / "spectral_kernel_rff.csv", index=False)
    return df, rdf


def dump_dd64_matrices(paths_dir: Path, df: pd.DataFrame, out_dir: Path) -> Path:
    """Export raw joint [E; G] Gram matrices & targets for rgsafemath_dd64_cond."""
    import struct

    out_dir.mkdir(parents=True, exist_ok=True)
    sys_specs = [
        ("uma_17_claisen", "Claisen", paths_dir / "uma_17_claisen_soap_lbfgs_idpp.con"),
        (
            "uma_09_parentdielsalder",
            "DielsAlder",
            paths_dir / "uma_09_parentdielsalder_soap_lbfgs_idpp.con",
        ),
    ]
    var_specs = [
        ("se_pullback_raw", "SE_pullback", "se"),
        ("matern52_pullback_raw", "Matern52_pullback", "matern52"),
        ("matern52_spectral", "Spectral_Matern52", "matern52"),
        ("matern72_pullback_raw", "Matern72_pullback", "matern72"),
        ("matern72_spectral", "Spectral_Matern72", "matern72"),
    ]
    manifest_lines: list[str] = []
    for sys_name, rxn_tag, con_path in sys_specs:
        frames = read_con_frames(con_path)
        pos = np.array([f["pos"] for f in frames])
        grads = np.array([f["grad"] for f in frames])
        energies = np.array([f["energy"] for f in frames])
        y = np.concatenate([energies - energies[0], grads.T.reshape(-1)]).astype(
            np.float64
        )
        geom = PrecomputedChartGeometry(pos, use_chart=True, scale_normalize=True)
        for vkey, ktag, kkind in var_specs:
            hit = df[(df["system"] == sys_name) & (df["variant"] == vkey)]
            if hit.empty:
                continue
            r = hit.iloc[0]
            K, _ = geom.assemble_with_derivatives(
                kkind,
                float(r["sf2"]),
                float(r["best_ell"]),
                float(r["residual_sf2"]),
                float(r["residual_ell"]),
            )
            K = np.asfortranarray(0.5 * (K + K.T), dtype=np.float64)
            bin_path = out_dir / f"{rxn_tag}_{ktag}.bin"
            with open(bin_path, "wb") as fh:
                fh.write(struct.pack("<i", int(K.shape[0])))
                fh.write(K.tobytes(order="F"))
                fh.write(y.tobytes())
            manifest_lines.append(f"{rxn_tag}\t{ktag}\t{len(frames)}\t{bin_path.name}")
    manifest = out_dir / "manifest.tsv"
    manifest.write_text("\n".join(manifest_lines) + "\n")
    print(f"Wrote {len(manifest_lines)} dd64 Gram matrices to {manifest}")
    return manifest


def _run_cutoff_study(paths_dir: Path, csv_dir: Path) -> pd.DataFrame:
    """Pullback and spectral Matern kernels on a rank-deficient chart.

    The Morse-pair chart restricted to pairs within 2.6 A of the anchor frame
    (bonds and 1-3 pairs, no torsions) has Jacobian rank below 3N - 6, and the
    forces have components in its kernel. On this chart the Cartesian residual
    of the spectral kernel carries signal the pullback cannot represent, unlike
    the all-pairs chart whose only null modes are rigid-body motions.
    """
    systems = [
        ("uma_17_claisen", paths_dir / "uma_17_claisen_soap_lbfgs_idpp.con"),
        (
            "uma_09_parentdielsalder",
            paths_dir / "uma_09_parentdielsalder_soap_lbfgs_idpp.con",
        ),
    ]
    cutoff = 2.6
    variants = [
        ("matern52_pullback_raw", "matern52", False),
        ("matern52_spectral", "matern52", True),
        ("matern72_pullback_raw", "matern72", False),
        ("matern72_spectral", "matern72", True),
    ]
    noise_e, noise_g = 1e-6, 1e-4
    rows = []
    for sys_name, con_path in systems:
        frames = read_con_frames(con_path)
        pos = np.array([f["pos"] for f in frames])
        grads = np.array([f["grad"] for f in frames])
        energies = np.array([f["energy"] for f in frames])
        geom = PrecomputedChartGeometry(pos, True, True, pair_cutoff=cutoff)
        # Per image: rank of J(x_i), and the share of the force in ker J(x_i).
        # Forces carry no net translation or torque, so this share is internal
        # motion the chart cannot see; each image uses its own Jacobian because
        # the rigid rotations depend on the geometry.
        ranks, fracs = [], []
        for j_i, g in zip(geom.js, grads):
            _, sv, vt = np.linalg.svd(j_i, full_matrices=True)
            r_i = int(np.sum(sv > sv[0] * 1e-10))
            ranks.append(r_i)
            fracs.append(
                float(np.linalg.norm(vt[r_i:] @ g) / max(np.linalg.norm(g), EPS))
            )
        min_rank = min(ranks)
        ker_frac = float(np.mean(fracs))
        fold_geom_cache: dict = {}
        fold_lam_cache: dict = {}
        fold_warm_cache: dict = {}
        full_lam_cache: dict = {}
        full_warm_cache: dict = {}
        for vkey, kkind, with_res in variants:
            fit = fit_nlml_hyperparameters(
                geom,
                kkind,
                energies,
                grads,
                with_res,
                noise_e=noise_e,
                noise_g=noise_g,
                lam_max_ref=full_lam_cache.get(kkind) if with_res else None,
                warm_start=full_warm_cache.get(kkind) if with_res else None,
            )
            diag = eval_spectral_diagnostics(
                fit["K"], energies, grads, noise_e=noise_e, noise_g=noise_g
            )
            if not with_res:
                full_lam_cache[kkind] = diag["lam_max_grad"]
                full_warm_cache[kkind] = (fit["sf2"], fit["ell"])
            loo = eval_nested_loo(
                geom,
                pos,
                energies,
                grads,
                kkind,
                True,
                True,
                with_res,
                noise_e=noise_e,
                noise_g=noise_g,
                fold_geom_cache=fold_geom_cache,
                fold_lam_cache=fold_lam_cache,
                fold_warm_cache=fold_warm_cache,
            )
            row = {
                "system": sys_name,
                "variant": vkey,
                "pair_cutoff": cutoff,
                "chart_dim": geom.chart_dim,
                "jac_rank": geom.jac_rank,
                "min_jac_rank": min_rank,
                "horizontal_dim": geom.dim - 6,
                "force_ker_frac": ker_frac,
                "nlml": fit["nlml"],
                "sf2": fit["sf2"],
                "best_ell": fit["ell"],
                "residual_sf2": fit["residual_sf2"],
                "residual_sf2_floor": fit["residual_sf2_floor"],
                "residual_ell": fit["residual_ell"],
                "opt_success": fit["opt_success"],
                "opt_nit": fit["opt_nit"],
                "at_bound": fit["at_bound"],
                **diag,
                **loo,
            }
            rows.append(row)
            print(
                f"[cutoff {sys_name} {vkey:22s}] rank={geom.jac_rank} (min {min_rank})/{geom.dim - 6} "
                f"ker_frac={ker_frac:.3f} NLML={fit['nlml']:8.1f} rsf2={fit['residual_sf2']:.2e} "
                f"(floor {fit['residual_sf2_floor']:.2e}) LOO_E={loo['loo_e_mae_meV']:.1f} meV "
                f"LOO_F={loo['loo_f_mae_eV_A']:.4f} eV/A",
                flush=True,
            )
    out = pd.DataFrame(rows)
    out.to_csv(csv_dir / "spectral_kernel_cutoff.csv", index=False)
    return out


SYSTEMS = (
    ("uma_17_claisen", "Claisen", TEAL),
    ("uma_09_parentdielsalder", "Diels–Alder", COPPER),
)


def _cell(df: pd.DataFrame, system: str, variant: str, col: str) -> float:
    return float(df[(df["system"] == system) & (df["variant"] == variant)][col].iloc[0])


def plot_figure(csv_dir: Path, fig_dir: Path) -> None:
    """Draw the kernel figure from the benchmark, cutoff and feature tables.

    Panel a compares the distinct kernels on the complete chart. Panel b follows
    the Matern-5/2 pullback through chart truncation, where the Cartesian
    residual has signal to carry. Panel c places every fit on error against
    conditioning. Panel d is the random-feature convergence.
    """
    df = pd.read_csv(csv_dir / "spectral_kernel_bench.csv")
    cdf = pd.read_csv(csv_dir / "spectral_kernel_cutoff.csv")
    rdf = pd.read_csv(csv_dir / "spectral_kernel_rff.csv")
    e_col, k_col = "loo_e_mae_meV", "kappa_reg"

    apply_style(NAT_COMP_SCI)
    fig, axes = journal_figure(
        NAT_COMP_SCI, "double", nrows=2, ncols=2, height=cm(12.4)
    )
    axes = np.asarray(axes).ravel()

    ax = axes[0]
    order = [
        "cart_matern52",
        "se_pullback_raw",
        "matern52_pullback_raw",
        "matern72_pullback_raw",
    ]
    short = [
        "Cartesian\nMatérn-5/2",
        "SE\npullback",
        "Matérn-5/2\npullback",
        "Matérn-7/2\npullback",
    ]
    x = np.arange(len(order))
    w = 0.36
    for off, (system, name, col) in zip((-w / 2, w / 2), SYSTEMS):
        vals = [_cell(df, system, k, e_col) for k in order]
        bars = ax.bar(x + off, vals, w - 0.03, color=col, label=name)
        ax.bar_label(bars, fmt="%.0f", fontsize=5.2, padding=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=5.6)
    ax.set_ylabel("Held-out energy MAE (meV)")
    ax.set_title("Complete chart")
    ax.legend(frameon=False, fontsize=5.6)

    ax = axes[1]
    stages = ["complete\nchart", "truncated\nchart", "truncated\n+ residual"]
    xs = np.arange(len(stages))
    for system, name, col in SYSTEMS:
        ys = [
            _cell(df, system, "matern52_pullback_raw", e_col),
            _cell(cdf, system, "matern52_pullback_raw", e_col),
            _cell(cdf, system, "matern52_spectral", e_col),
        ]
        ax.plot(
            xs, ys, color=col, marker="o", markersize=5.0, linewidth=1.6, label=name
        )
        for xi, yi in zip(xs, ys):
            ax.annotate(
                f"{yi:.0f}",
                (xi, yi),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=5.2,
            )
        ax.axhline(
            _cell(df, system, "cart_matern52", e_col),
            color=col,
            linestyle="--",
            linewidth=0.8,
        )
    ax.plot(
        [], [], color=SLATE, linestyle="--", linewidth=0.8, label="Cartesian kernel"
    )
    ax.set_yscale("log")
    ax.set_xlim(-0.35, 2.35)
    ax.set_xticks(xs)
    ax.set_xticklabels(stages, fontsize=5.6)
    ax.set_ylabel("Held-out energy MAE (meV)")
    cut = float(cdf["pair_cutoff"].iloc[0])
    ax.set_title(f"Matérn-5/2 pullback, chart cut at {cut:g} Å")
    ax.legend(frameon=False, fontsize=5.6, loc="upper left")

    ax = axes[2]
    groups = (
        ("Cartesian", "s", df, ("cart_matern52",), True),
        ("SE pullback", "^", df, ("se_pullback_raw",), True),
        (
            "Matérn pullback",
            "o",
            df,
            ("matern52_pullback_raw", "matern72_pullback_raw"),
            True,
        ),
        (
            "truncated",
            "X",
            cdf,
            ("matern52_pullback_raw", "matern72_pullback_raw"),
            False,
        ),
        (
            "truncated + residual",
            "D",
            cdf,
            ("matern52_spectral", "matern72_spectral"),
            True,
        ),
    )
    for label, marker, table, variants, filled in groups:
        for system, _name, col in SYSTEMS:
            for v in variants:
                ax.scatter(
                    _cell(table, system, v, k_col),
                    _cell(table, system, v, e_col),
                    marker=marker,
                    s=26,
                    linewidths=1.0,
                    edgecolors=col,
                    facecolors=col if filled else "none",
                    zorder=3,
                )
        ax.scatter(
            [],
            [],
            marker=marker,
            s=22,
            linewidths=1.0,
            edgecolors=SLATE,
            facecolors=SLATE if filled else "none",
            label=label,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Gram condition number $\kappa(K_{\mathrm{reg}})$")
    ax.set_ylabel("Held-out energy MAE (meV)")
    ax.set_title("Error against conditioning")
    ax.legend(frameon=False, fontsize=5.2, loc="upper left")

    ax = axes[3]
    for kind, col, lbl, mk in (
        ("matern52", TEAL, "Matérn-5/2", "o"),
        ("matern72", INDIGO, "Matérn-7/2", "s"),
    ):
        sub = rdf[rdf["smoothness"] == kind]
        ax.errorbar(
            sub["n_features"],
            sub["rel_frob_err_mean"],
            yerr=sub["rel_frob_err_std"],
            color=col,
            marker=mk,
            markersize=4.0,
            linewidth=1.4,
            capsize=2.0,
            label=lbl,
        )
    ms = np.array([64.0, 4096.0])
    ref0 = float(
        rdf[(rdf["smoothness"] == "matern52") & (rdf["n_features"] == 64)][
            "rel_frob_err_mean"
        ].iloc[0]
    )
    ax.plot(
        ms,
        ref0 * np.sqrt(64.0 / ms),
        linestyle="--",
        color=SLATE,
        linewidth=0.9,
        label=r"$M^{-1/2}$",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Random features $M$")
    ax.set_ylabel(r"$\|\Psi\Psi^\top - K_{EG}\|_F / \|K_{EG}\|_F$")
    ax.set_title("Random-feature convergence")
    ax.legend(frameon=False, fontsize=5.6, loc="lower left")

    label_panels(list(axes), journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, fig_dir / "fig_spectral_kernel.pdf")
    plt.close(fig)
    print("Saved", fig_dir / "fig_spectral_kernel.pdf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--dump-dd64-dir", type=Path, default=None)
    ap.add_argument(
        "--cutoff-study",
        action="store_true",
        help="only run the rank-deficient (pair cutoff) chart study",
    )
    args = ap.parse_args()
    paths_dir = args.results / "paths"
    csv_dir = args.results / "csv"
    fig_dir = args.results / "figures"

    if args.cutoff_study:
        _run_cutoff_study(paths_dir, csv_dir)
        plot_figure(csv_dir, fig_dir)
        return

    if args.plot_only:
        plot_figure(csv_dir, fig_dir)
        return

    df, _ = _run_benchmarks(paths_dir, csv_dir)
    if args.dump_dd64_dir is not None:
        dump_dd64_matrices(paths_dir, df, args.dump_dd64_dir)


if __name__ == "__main__":
    main()
