"""Proposition 1 on a model surface: the pullback metric keeps every stationary
point and its Morse index, and moves the basins of attraction.

The surface is the Mueller--Brown potential. The chart is the inverse distance
to one fixed anchor below the surface, z(x) = 1/|x - a|, with its analytic
Jacobian,
so G(x) = J(x)^T J(x) + lambda_eff(x) I with lambda_eff = lambda * tr(J^T J)/2,
normalized to unit mean eigenvalue as in the descriptor solvers. Steepest
descent is integrated in the Euclidean metric and in G from every point of a
grid; each start is labelled by the minimum it reaches.

Writes results/figures/fig_metric_theory.pdf,
results/csv/metric_theory_critical_points.csv and
results/csv/metric_theory_basins.csv.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from chemparseplot.plot.journal import cm, journal_figure, label_panels, save_figure
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from figstyle import CARTESIAN, NAT_COMP_SCI, NEUTRAL, SOAP

# Mueller--Brown parameters.
MB_A = np.array([-200.0, -100.0, -170.0, 15.0])
MB_a = np.array([-1.0, -1.0, -6.5, 0.7])
MB_b = np.array([0.0, 0.0, 11.0, 0.6])
MB_c = np.array([-10.0, -10.0, -6.5, 0.7])
MB_X0 = np.array([1.0, 0.0, -0.5, -1.0])
MB_Y0 = np.array([0.0, 0.5, 1.5, 1.0])

ANCHORS = np.array([[-0.2, -0.6]])
LAMBDA = 0.1
DOMAIN = (-1.5, 1.2, -0.4, 2.0)
GUESSES = {
    "min A": (-0.56, 1.44),
    "min B": (0.62, 0.03),
    "min C": (-0.05, 0.47),
    "TS 1": (-0.82, 0.62),
    "TS 2": (0.21, 0.29),
}

# The Riemannian descent takes the teal of the metric charts. The saddles and
# the starts that change basin share one accent; the Euclidean descent is
# neutral.
TEAL = SOAP
CORAL = CARTESIAN
SLATE = NEUTRAL
BASIN_COLORS = ["#D5E8E4", "#F6D9E3", "#DCE9F8"]


def energy_grad_hess(p: np.ndarray):
    """Energy, gradient and Hessian of Mueller--Brown at points p[..., 2]."""
    x = p[..., 0][..., None]
    y = p[..., 1][..., None]
    dx = x - MB_X0
    dy = y - MB_Y0
    q = MB_a * dx**2 + MB_b * dx * dy + MB_c * dy**2
    f = MB_A * np.exp(q)
    qx = 2 * MB_a * dx + MB_b * dy
    qy = MB_b * dx + 2 * MB_c * dy
    e = f.sum(-1)
    g = np.stack([(f * qx).sum(-1), (f * qy).sum(-1)], -1)
    hxx = (f * (qx * qx + 2 * MB_a)).sum(-1)
    hxy = (f * (qx * qy + MB_b)).sum(-1)
    hyy = (f * (qy * qy + 2 * MB_c)).sum(-1)
    h = np.stack([np.stack([hxx, hxy], -1), np.stack([hxy, hyy], -1)], -2)
    return e, g, h


def metric(p: np.ndarray) -> np.ndarray:
    """Unit-mean-eigenvalue ridge pullback metric of the inverse-distance chart."""
    d = p[..., None, :] - ANCHORS  # [..., K, 2]
    r = np.linalg.norm(d, axis=-1, keepdims=True)
    jac = -d / r**3  # dz_k/dx = -(x - a_k)/|x - a_k|^3
    jtj = np.einsum("...ki,...kj->...ij", jac, jac)
    tr = np.trace(jtj, axis1=-2, axis2=-1)[..., None, None]
    g = jtj + LAMBDA * tr / 2 * np.eye(2)
    return g / (np.trace(g, axis1=-2, axis2=-1)[..., None, None] / 2)


def critical_points() -> dict[str, np.ndarray]:
    out = {}
    for name, x0 in GUESSES.items():
        x = np.array(x0, float)
        for _ in range(50):
            _, g, h = energy_grad_hess(x)
            x = x - np.linalg.solve(h, g)
        out[name] = x
    return out


def descend(starts: np.ndarray, riemannian: bool, steps: int = 2500, h: float = 2e-4, record: bool = False):
    x = starts.copy()
    path = [x.copy()]
    for _ in range(steps):
        _, g, _ = energy_grad_hess(x)
        d = np.linalg.solve(metric(x), g[..., None])[..., 0] if riemannian else g
        n = np.linalg.norm(d, axis=-1, keepdims=True)
        x = x - h * d / np.maximum(1.0, h * n / 0.01)
        if record:
            path.append(x.copy())
    return x, np.array(path)


def label(ends: np.ndarray, minima: np.ndarray) -> np.ndarray:
    dist = np.linalg.norm(ends[:, None, :] - minima[None], axis=-1)
    lab = dist.argmin(1)
    lab[dist.min(1) > 0.05] = -1
    return lab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--grid", type=int, default=200)
    args = ap.parse_args()
    (args.results / "figures").mkdir(parents=True, exist_ok=True)
    (args.results / "csv").mkdir(parents=True, exist_ok=True)

    cps = critical_points()
    minima = np.array([cps[k] for k in cps if k.startswith("min")])

    rows = []
    for name, x in cps.items():
        e, g, h = energy_grad_hess(x)
        gm = metric(x)
        lc = np.linalg.cholesky(gm)
        li = np.linalg.inv(lc)
        ev_e = np.linalg.eigvalsh(h)
        ev_r = np.linalg.eigvalsh(li @ h @ li.T)
        rows.append(
            {
                "point": name,
                "x": x[0],
                "y": x[1],
                "energy": e,
                "grad_norm": float(np.linalg.norm(g)),
                "riem_grad_norm": float(np.linalg.norm(np.linalg.solve(gm, g))),
                "eig_euclid_1": ev_e[0],
                "eig_euclid_2": ev_e[1],
                "eig_metric_1": ev_r[0],
                "eig_metric_2": ev_r[1],
                "index_euclid": int((ev_e < 0).sum()),
                "index_metric": int((ev_r < 0).sum()),
            }
        )
    with (args.results / "csv" / "metric_theory_critical_points.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    x0, x1, y0, y1 = DOMAIN
    gx, gy = np.meshgrid(np.linspace(x0, x1, args.grid), np.linspace(y0, y1, args.grid))
    starts = np.stack([gx.ravel(), gy.ravel()], -1)
    e_start = energy_grad_hess(starts)[0]
    keep = e_start < 150.0
    ends_e, _ = descend(starts, riemannian=False)
    ends_r, _ = descend(starts, riemannian=True)
    lab_e = label(ends_e, minima)
    lab_r = label(ends_r, minima)
    valid = keep & (lab_e >= 0) & (lab_r >= 0)
    changed = valid & (lab_e != lab_r)
    with (args.results / "csv" / "metric_theory_basins.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["grid", "starts", "changed", "changed_pct"])
        w.writerow([args.grid, int(valid.sum()), int(changed.sum()), 100.0 * changed.sum() / valid.sum()])

    # One start whose basin changes, for the example paths.
    idx = np.flatnonzero(changed)
    # The example start sits well inside the changed region: the changed start
    # with the most changed neighbours on the grid.
    cmask = changed.reshape(gx.shape).astype(float)
    dens = sum(np.roll(np.roll(cmask, i, 0), j, 1) for i in range(-6, 7) for j in range(-6, 7))
    pick = idx[np.argmax(dens.ravel()[idx])] if idx.size else int(np.flatnonzero(valid)[0])
    _, path_e = descend(starts[pick : pick + 1], riemannian=False, record=True)
    _, path_r = descend(starts[pick : pick + 1], riemannian=True, record=True)

    fig, axes = journal_figure(NAT_COMP_SCI, "double", nrows=1, ncols=4, height=cm(5.6))
    egrid = energy_grad_hess(np.stack([gx, gy], -1))[0]
    levels = np.linspace(-150, 100, 16)
    cmap = ListedColormap(BASIN_COLORS)

    def surface(ax):
        ax.contour(gx, gy, np.minimum(egrid, 120), levels=levels, colors=SLATE, linewidths=0.35, alpha=0.7)
        for name, x in cps.items():
            if name.startswith("min"):
                ax.plot(*x, "o", ms=3.2, mfc="white", mec="black", mew=0.7, zorder=5)
            else:
                ax.plot(*x, "X", ms=4.0, mfc=CORAL, mec="black", mew=0.5, zorder=5)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    # a: the surface in relief, with the two descents from one start.
    spec = axes[0].get_subplotspec()
    axes[0].remove()
    ax3 = fig.add_subplot(spec, projection="3d")
    cap = 100.0
    zgrid = np.where(egrid <= cap, egrid, np.nan)
    ax3.plot_surface(
        gx, gy, zgrid, cmap="GnBu_r", vmin=-150, vmax=cap + 60, rcount=100, ccount=100,
        linewidth=0, antialiased=False, alpha=0.6, rasterized=True,
    )

    def lifted(path):
        xy = path[::8, 0, :]
        return xy[:, 0], xy[:, 1], np.minimum(energy_grad_hess(xy)[0], cap) + 3.0

    ax3.plot(*lifted(path_e), color=SLATE, lw=1.1, ls="--", zorder=10)
    ax3.plot(*lifted(path_r), color=TEAL, lw=1.3, zorder=11)
    e_pick = min(float(e_start[pick]), cap) + 3.0
    ax3.plot([starts[pick, 0]], [starts[pick, 1]], [e_pick], "*", ms=6, color="black", zorder=12)
    for name, x in cps.items():
        ez = float(energy_grad_hess(x)[0]) + 3.0
        if name.startswith("min"):
            ax3.plot([x[0]], [x[1]], [ez], "o", ms=3.2, mfc="white", mec="black", mew=0.7, zorder=12)
        else:
            ax3.plot([x[0]], [x[1]], [ez], "X", ms=4.0, mfc=CORAL, mec="black", mew=0.5, zorder=12)
    ax3.set_xlim(x0, x1)
    ax3.set_ylim(y0, y1)
    ax3.set_zlim(-150, cap)
    ax3.view_init(elev=44, azim=-68)
    ax3.set_box_aspect((x1 - x0, y1 - y0, 1.2))
    ax3.set_axis_off()
    ax3.set_title("one start, two minima", fontsize=7)
    ax3.text2D(0.0, 1.0, "a", transform=ax3.transAxes, fontweight="bold", fontsize=8.5, va="bottom")

    # b: Euclidean basins. c: basins in the metric, with its unit ellipses
    # and the starts that changed minimum drawn solid.
    for ax, lab, title in ((axes[1], lab_e, "Euclidean basins"), (axes[2], lab_r, "basins in the metric")):
        img = np.where(keep & (lab >= 0), lab, np.nan).reshape(gx.shape)
        ax.pcolormesh(gx, gy, img, cmap=cmap, vmin=-0.5, vmax=2.5, shading="auto", rasterized=True)
        surface(ax)
        ax.set_title(title, fontsize=7)
    moved = np.where(changed, 1.0, np.nan).reshape(gx.shape)
    axes[2].pcolormesh(
        gx, gy, moved, cmap=ListedColormap([CORAL]), vmin=0, vmax=1, alpha=0.55, shading="auto", rasterized=True
    )
    for gxp in np.linspace(x0 + 0.25, x1 - 0.25, 5):
        for gyp in np.linspace(y0 + 0.25, y1 - 0.25, 5):
            pt = np.array([gxp, gyp])
            w, v = np.linalg.eigh(np.linalg.inv(metric(pt)))
            ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
            axes[2].add_patch(
                Ellipse(pt, 0.15 * np.sqrt(w[1]), 0.15 * np.sqrt(w[0]), angle=ang, fc="none", ec=TEAL, lw=0.6, zorder=4)
            )
    axes[2].plot(*ANCHORS.T, "s", ms=3.0, color=TEAL, mec="black", mew=0.4, clip_on=False, zorder=6)
    axes[2].annotate(
        "anchor $a$",
        xy=ANCHORS[0],
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=5.5,
        va="center",
        annotation_clip=False,
    )
    axes[2].set_title(
        f"metric basins, {100.0 * changed.sum() / valid.sum():.0f}% moved", fontsize=7
    )
    for ax in axes[1:3]:
        ax.plot(path_e[:, 0, 0], path_e[:, 0, 1], color=SLATE, lw=0.9, ls="--", zorder=7)
        ax.plot(path_r[:, 0, 0], path_r[:, 0, 1], color=TEAL, lw=1.0, zorder=7)
        ax.plot(*starts[pick], "*", ms=5, color="black", zorder=8)
        ax.set_ylabel("$y$", labelpad=1)
    axes[1].set_xlabel("$x$", labelpad=1)
    axes[2].set_xlabel("$x$", labelpad=1, loc="right")
    # One key for the two descents, under the relief that first shows them.
    fig.legend(
        handles=[
            Line2D([], [], color=SLATE, lw=0.9, ls="--", label="Euclidean descent"),
            Line2D([], [], color=TEAL, lw=1.0, label="Riemannian descent"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 0.0),
        fontsize=5.5,
        frameon=False,
        handlelength=2.0,
        borderaxespad=0.2,
    )

    ax = axes[3]
    ee = np.array([[r["eig_euclid_1"], r["eig_euclid_2"]] for r in rows]).ravel()
    er = np.array([[r["eig_metric_1"], r["eig_metric_2"]] for r in rows]).ravel()
    kind = np.repeat([r["point"].startswith("min") for r in rows], 2)
    # Signed decades, sign(v) log10|v|: every eigenvalue here exceeds 10^2 in
    # magnitude, so the band around zero is empty and is drawn as a gap.
    def sl(v):
        return np.sign(v) * np.log10(np.abs(v))

    ee, er = sl(ee), sl(er)
    ax.axhspan(-1.6, 1.6, color="#f3f3f3", lw=0, zorder=0)
    ax.axvspan(-1.6, 1.6, color="#f3f3f3", lw=0, zorder=0)
    ax.fill_between([-4.6, -1.6], 1.6, 4.6, color="#fbe9ee", lw=0, zorder=0)
    ax.fill_between([1.6, 4.6], -4.6, -1.6, color="#fbe9ee", lw=0, zorder=0)
    ax.text(-3.1, 3.1, "sign\nflipped", ha="center", va="center", fontsize=5.5, color="#a0526b")
    ax.text(3.1, -3.1, "sign\nflipped", ha="center", va="center", fontsize=5.5, color="#a0526b")
    ax.scatter(ee[kind], er[kind], s=12, facecolors="white", edgecolors="black", linewidths=0.6, zorder=3)
    ax.scatter(ee[~kind], er[~kind], s=16, marker="X", color=CORAL, edgecolors="black", linewidths=0.4, zorder=3)
    ticks = [-4, -2, 2, 4]
    names = [r"$-10^{4}$", r"$-10^{2}$", r"$10^{2}$", r"$10^{4}$"]
    for setter, lim in ((ax.set_xticks, ax.set_xlim), (ax.set_yticks, ax.set_ylim)):
        setter(ticks, names)
        lim(-4.6, 4.6)
    ax.tick_params(labelsize=5.5)
    ax.set_xlabel(r"eigenvalue of $H$")
    ax.set_ylabel(r"eigenvalue of $G^{-1/2} H G^{-1/2}$")
    ax.set_title("Morse index kept", fontsize=7)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    label_panels(list(axes[1:]), labels=["b", "c", "d"], journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, args.results / "figures" / "fig_metric_theory.pdf", dpi=300)
    print(f"changed basins: {changed.sum()}/{valid.sum()}; indices: {[(r['point'], r['index_euclid'], r['index_metric']) for r in rows]}")


if __name__ == "__main__":
    main()
