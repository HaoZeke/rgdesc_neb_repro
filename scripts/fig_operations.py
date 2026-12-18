"""One metric across the operations on a PES, from the archived records.

Panels, each comparing the Euclidean (Cartesian) metric with the descriptor
pullback metric on the same tasks:

  a  local relaxation: evaluations per Baker task (results/csv/rgmin_descriptor_relax.csv)
  b  single-ended multi-saddle search on LJ7: distinct index-1 mechanisms against
     cumulative force calls (results/csv/multisaddle_lj7_akmc.csv)
  c  double-ended CI-NEB: per-task force calls, Cartesian against each chart
     (results/csv/mlip_neb.csv)
  d  CI-NEB: fraction of tasks with a certified saddle on the concerted
     pathway within a force-call budget (same records)

Writes results/figures/fig_operations.pdf.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

# Cartesian/Euclidean is the neutral reference; the three charts carry the
# first three slots of a colour-vision-checked categorical palette.
GREY = "#6b6b6b"
SOAP = "#257de0"
ACE = "#f47230"
MORSE = "#00a884"
INK = "#191919"
MUTE = "#8a8a8a"
CHART = {"soap": ("SOAP", SOAP), "ace": ("ACE", ACE), "morse_pair": ("Morse-pair", MORSE)}

NAMES = {
    "01_hcn": "HCN",
    "03_h2co": "H$_2$CO",
    "09_parentdielsalder": "Diels–Alder",
    "14_vinyl_alcohol": "vinyl alcohol",
    "17_claisen": "Claisen",
    "19_hnccs": "HNCCS",
}
POT = {"uma": "UMA", "metatomic": "PET-MAD"}
# The Cartesian UMA Claisen band converged to the dissociated radical-pair
# saddle (2.26 eV), not the concerted transition structure.
WRONG_SADDLE = {("uma_17_claisen", "cartesian_cineb")}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 7,
            "axes.titlesize": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.linewidth": 0.6,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.minor.size": 1.5,
            "ytick.minor.size": 1.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )


def plain_log(ax, axis: str = "x") -> None:
    fmt = FuncFormatter(lambda v, _p: f"{v:g}")
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_formatter(fmt)
    target.set_minor_formatter(FuncFormatter(lambda _v, _p: ""))


def task_name(backend: str, system: str) -> str:
    return f"{NAMES[system]} · {POT[backend]}"


def panel_relax(ax, df: pd.DataFrame) -> None:
    piv = df.pivot_table(index=["backend", "system"], columns="solver", values="evals")
    piv = piv.sort_values("lbfgs_euclidean")
    y = np.arange(len(piv))
    for yi, (_, r) in zip(y, piv.iterrows()):
        lo = min(r["lbfgs_euclidean"], r["rlbfgs_morse_manifold"], r["rlbfgs_soap_manifold"])
        hi = max(r["lbfgs_euclidean"], r["rlbfgs_morse_manifold"], r["rlbfgs_soap_manifold"])
        ax.plot([lo, hi], [yi, yi], color="#d9d9d9", lw=1.6, solid_capstyle="round", zorder=1)
    ax.scatter(piv["lbfgs_euclidean"], y, s=16, color=GREY, zorder=3, edgecolors="white", linewidths=0.5)
    ax.scatter(piv["rlbfgs_soap_manifold"], y, s=16, color=SOAP, zorder=3, edgecolors="white", linewidths=0.5)
    ax.scatter(piv["rlbfgs_morse_manifold"], y, s=16, color=MORSE, zorder=4, edgecolors="white", linewidths=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([task_name(b, s) for b, s in piv.index], fontsize=5.8)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xscale("log")
    plain_log(ax)
    ax.set_xlabel("energy and force evaluations")
    ax.set_title("Relaxation to the nearest minimum", loc="left", fontweight="bold")
    ax.legend(
        handles=[
            Line2D([], [], ls="", marker="o", ms=4, color=GREY, label="Euclidean L-BFGS"),
            Line2D([], [], ls="", marker="o", ms=4, color=MORSE, label="Riemannian, Morse-pair"),
            Line2D([], [], ls="", marker="o", ms=4, color=SOAP, label="Riemannian, SOAP"),
        ],
        loc="lower right",
        fontsize=5.8,
        handletextpad=0.2,
        borderaxespad=0.1,
    )
    ax.grid(axis="x", which="major", color="#ececec", lw=0.5)
    ax.set_axisbelow(True)


def panel_multisaddle(ax, df: pd.DataFrame) -> None:
    spec = [
        ("cartesian_random", "Cartesian, random launches", GREY, "--"),
        ("riemannian_g_inv", "Riemannian minimum mode", "#8fbdf0", "-"),
        ("riemannian_deflated", "Riemannian + deflation", SOAP, "-"),
    ]
    xmax = df["cum_force_calls"].max()
    for key, label, col, ls in spec:
        sub = df[df["policy"] == key].sort_values("launch_idx")
        x = np.concatenate([[0], sub["cum_force_calls"].to_numpy()])
        yv = np.concatenate([[0], sub["cum_unique_mechanisms"].to_numpy()])
        ax.step(x / 1e3, yv, where="post", color=col, lw=1.4, ls=ls, zorder=3 if key == "riemannian_deflated" else 2)
        first_full = sub[sub["cum_unique_mechanisms"] == sub["cum_unique_mechanisms"].max()].iloc[0]
        ax.plot(first_full["cum_force_calls"] / 1e3, first_full["cum_unique_mechanisms"], "o", ms=3.2, color=col, zorder=4)
        ax.annotate(
            label,
            (x[-1] / 1e3, yv[-1]),
            xytext=(3, {"cartesian_random": 5, "riemannian_g_inv": -6, "riemannian_deflated": -1}[key]),
            textcoords="offset points",
            fontsize=5.8,
            color=INK,
            va="center",
            ha="left",
        )
    ax.set_xlim(0, xmax / 1e3 * 1.02)
    ax.set_ylim(0, df["cum_unique_mechanisms"].max() + 0.6)
    ax.set_yticks(range(0, int(df["cum_unique_mechanisms"].max()) + 1))
    ax.set_xlabel("cumulative force calls (thousands)")
    ax.set_ylabel("distinct index-1 mechanisms")
    ax.set_title("Single-ended saddle search, LJ$_7$", loc="left", fontweight="bold")
    ax.grid(axis="y", color="#ececec", lw=0.5)
    ax.set_axisbelow(True)


def neb_rows(df: pd.DataFrame) -> pd.DataFrame:
    cart = df[df["method"] == "cartesian_cineb"].set_index("system")
    out = []
    for r in df[df["method"] == "descriptor_cineb"].itertuples():
        c = cart.loc[r.system]
        out.append(
            {
                "system": r.system,
                "chart": r.descriptor,
                "potential": r.system.split("_")[0],
                "cart_calls": float(c["force_calls"]),
                "cart_ok": str(c["converged"]).lower() == "true" and (r.system, "cartesian_cineb") not in WRONG_SADDLE,
                "cart_wrong": (r.system, "cartesian_cineb") in WRONG_SADDLE,
                "riem_calls": float(r.force_calls),
                "riem_ok": str(r.converged).lower() == "true",
            }
        )
    return pd.DataFrame(out)


def panel_neb_pairs(ax, df: pd.DataFrame) -> None:
    rows = neb_rows(df)
    lo, hi = 50, 2200
    ax.fill_between([lo, hi], [lo, lo], [lo, hi], color="#eef5fd", zorder=0, lw=0)
    ax.plot([lo, hi], [lo, hi], color=MUTE, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(1500, 90, "metric needs\nfewer calls", fontsize=5.8, color="#4d7fb8", ha="right", va="bottom")
    for chart, (label, col) in CHART.items():
        sub = rows[rows["chart"] == chart]
        for pot, marker in (("uma", "o"), ("metatomic", "D")):
            s = sub[sub["potential"] == pot]
            ok = s["cart_ok"]
            ax.scatter(s.loc[ok, "cart_calls"], s.loc[ok, "riem_calls"], s=14 if marker == "o" else 11,
                       marker=marker, color=col, edgecolors="white", linewidths=0.4, zorder=3)
            ax.scatter(s.loc[~ok, "cart_calls"], s.loc[~ok, "riem_calls"], s=14 if marker == "o" else 11,
                       marker=marker, facecolors="white", edgecolors=col, linewidths=0.9, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    for a in ("x", "y"):
        plain_log(ax, a)
    ax.set_xticks([100, 200, 500, 1000, 2000])
    ax.set_yticks([100, 200, 500, 1000, 2000])
    ax.set_aspect("equal")
    ax.set_xlabel("Cartesian CI-NEB force calls")
    ax.set_ylabel("Riemannian CI-NEB force calls")
    ax.set_title("Double-ended band, per task", loc="left", fontweight="bold")
    handles = [Line2D([], [], ls="", marker="o", ms=3.8, color=col, label=label) for label, col in CHART.values()]
    handles += [
        Line2D([], [], ls="", marker="o", ms=3.8, color=MUTE, label="UMA-S-1.1"),
        Line2D([], [], ls="", marker="D", ms=3.2, color=MUTE, label="PET-MAD"),
        Line2D([], [], ls="", marker="o", ms=3.8, mfc="white", mec=MUTE, label="Cartesian band failed"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=5.6, handletextpad=0.1, borderaxespad=0.0,
              labelspacing=0.25, ncol=1)


def panel_cactus(ax, df: pd.DataFrame) -> None:
    rows = neb_rows(df)
    cart = rows.drop_duplicates("system")
    budget = np.logspace(np.log10(80), np.log10(1600), 400)

    def curve(calls, ok):
        calls = np.asarray(calls)[np.asarray(ok)]
        return (calls[:, None] <= budget).sum(0) / len(ok)

    series = [("Cartesian", curve(cart["cart_calls"], cart["cart_ok"]), GREY, "--")]
    for chart, (label, col) in CHART.items():
        s = rows[rows["chart"] == chart]
        series.append((label, curve(s["riem_calls"], s["riem_ok"]), col, "-"))
    ends = []
    for label, frac, col, ls in series:
        ax.plot(budget, frac, color=col, lw=1.4, ls=ls, drawstyle="steps-post", zorder=3)
        ends.append((label, frac[-1], col))
    # Direct labels at the right edge, nudged apart.
    ends.sort(key=lambda t: t[1])
    placed = []
    for label, yv, col in ends:
        y = yv
        while any(abs(y - p) < 0.075 for p in placed):
            y += 0.075
        placed.append(y)
        ax.annotate(label, (budget[-1], yv), xytext=(budget[-1] * 1.04, y), fontsize=5.8, color=INK,
                    va="center", annotation_clip=False,
                    arrowprops={"arrowstyle": "-", "color": col, "lw": 0.5} if abs(y - yv) > 0.01 else None)
    ax.set_xscale("log")
    plain_log(ax)
    ax.set_xticks([100, 200, 500, 1000])
    ax.set_xlim(budget[0], budget[-1])
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.0%}"))
    ax.set_xlabel("force-call budget per task")
    ax.set_ylabel("tasks with the concerted saddle certified")
    ax.set_title("Double-ended band, all tasks", loc="left", fontweight="bold")
    ax.grid(axis="y", color="#ececec", lw=0.5)
    ax.set_axisbelow(True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args()
    csv = args.results / "csv"
    style()
    fig = plt.figure(figsize=(17.8 / 2.54, 12.2 / 2.54))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], hspace=0.5, wspace=0.42,
                          left=0.13, right=0.88, top=0.95, bottom=0.08)
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    panel_relax(axes[0], pd.read_csv(csv / "rgmin_descriptor_relax.csv"))
    panel_multisaddle(axes[1], pd.read_csv(csv / "multisaddle_lj7_akmc.csv"))
    neb = pd.read_csv(csv / "mlip_neb.csv")
    panel_neb_pairs(axes[2], neb)
    panel_cactus(axes[3], neb)
    for ax, letter in zip(axes, "abcd"):
        ax.text(-0.02, 1.06, letter, transform=ax.transAxes, fontweight="bold", fontsize=8.5,
                ha="right", va="bottom")
    (args.results / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(args.results / "figures" / "fig_operations.pdf")


if __name__ == "__main__":
    main()
