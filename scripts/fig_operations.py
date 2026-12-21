"""One metric across the operations on a PES, from the archived records.

Panels, each comparing the Euclidean (Cartesian) metric with the descriptor
pullback metric on the same tasks:

  a  CI-NEB force calls against a rigid rotation of the product endpoint
     (results/csv/rotation_invariance_sweep.csv)
  b  single-ended multi-saddle search on LJ7: index-1 saddles found against
     cumulative force calls, mean over paired seeds (results/csv/multisaddle_lj7_seeds.csv)
  c  double-ended CI-NEB: per-task force calls, Cartesian against each chart
     (results/csv/mlip_neb.csv)
  d  CI-NEB: Dolan--More performance profile of force calls over the same
     tasks, a task counting only when the concerted saddle is certified

Writes results/figures/fig_operations.pdf.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from chemparseplot.parse.benchmark import performance_ratios
from chemparseplot.plot.journal import (
    JournalPreset,
    cm,
    direct_labels,
    journal_figure,
    label_panels,
    save_figure,
)
from chemparseplot.plot.palette import RUHI_COLORS
from matplotlib.ticker import FuncFormatter

# Cartesian/Euclidean is the neutral reference; the three charts carry the
# first three slots of a colour-vision-checked categorical palette.
NAT_COMP_SCI = JournalPreset(
    key="natcompsci",
    name="Nature Computational Science",
    widths={"single": cm(8.9), "double": cm(17.8)},
    max_height=cm(23.0),
    class_sizes=(8.5, 7.5, 6.5),
    min_text=5.5,
    min_line=0.5,
    raster_dpi=600,
    fonts=("Helvetica", "Arial"),
    panel_label="{}",
    sources=(
        "https://www.nature.com/natcomputsci/submission-guidelines/preparing-your-submission",
    ),
)
GREY = RUHI_COLORS["magenta"]
SOAP = RUHI_COLORS["teal"]
ACE = RUHI_COLORS["sky"]
MORSE = RUHI_COLORS["coral"]
INK = "#191919"
MUTE = "#8a8a8a"
CHART = {
    "soap": ("SOAP", SOAP),
    "ace": ("ACE", ACE),
    "morse_pair": ("Morse-pair", MORSE),
}

# The Cartesian UMA Claisen band converged to the dissociated radical-pair
# saddle (2.26 eV), not the concerted transition structure.
WRONG_SADDLE = {("uma_17_claisen", "cartesian_cineb")}


def plain_log(ax, axis: str = "x") -> None:
    fmt = FuncFormatter(lambda v, _p: f"{v:g}")
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_formatter(fmt)
    target.set_minor_formatter(FuncFormatter(lambda _v, _p: ""))


ROTATION = {
    "cartesian_kabsch": ("Cartesian, Kabsch-aligned", MUTE),
    "cartesian_cineb": ("Cartesian", GREY),
    "morse_oas": ("Morse-pair", MORSE),
    "soap_oas": ("SOAP", SOAP),
}
ROTATION_SYSTEMS = {
    "uma_03_h2co": ("H$_2$CO", "-", 4.2),
    "uma_01_hcn": ("HCN", "--", 3.0),
}


def panel_rotation(ax, df: pd.DataFrame) -> None:
    """Force calls of one band against the rigid rotation of its product.

    A filled marker is a certified saddle and an open one a run that spent its
    step budget, drawn at the calls it used.
    """
    for system, (_, ls, ms) in ROTATION_SYSTEMS.items():
        for method, (_, col) in ROTATION.items():
            sub = df[(df["system"] == system) & (df["method"] == method)].sort_values(
                "angle_deg"
            )
            ok = sub["converged"].astype(str).str.lower() == "true"
            ax.plot(
                sub["angle_deg"], sub["force_calls"], ls=ls, lw=1.1, color=col, zorder=2
            )
            ax.plot(
                sub["angle_deg"][ok],
                sub["force_calls"][ok],
                ls="",
                marker="o",
                ms=ms,
                color=col,
                zorder=3,
            )
            ax.plot(
                sub["angle_deg"][~ok],
                sub["force_calls"][~ok],
                ls="",
                marker="o",
                ms=ms,
                mfc="white",
                mec=col,
                mew=0.9,
                zorder=3,
            )
    ax.set_yscale("log")
    plain_log(ax, "y")
    ax.set_xticks(np.arange(0, 181, 30))
    ax.set_xlabel("rigid rotation of the product endpoint (°)")
    ax.set_ylabel("CI-NEB force calls")
    ax.set_title("Endpoint rotation", loc="left", fontweight="bold")
    handles = [
        Line2D([], [], ls="-", lw=1.1, marker="o", ms=3.6, color=col, label=name)
        for name, col in ROTATION.values()
    ]
    handles += [
        Line2D([], [], ls=ls, lw=1.1, color=INK, label=name)
        for name, ls, _ in ROTATION_SYSTEMS.values()
    ]
    handles.append(
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=3.6,
            mfc="white",
            mec=INK,
            mew=0.9,
            label="not converged",
        )
    )
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.2),
        ncol=4,
        fontsize=5.6,
        handletextpad=0.3,
        columnspacing=0.8,
    )
    ax.grid(axis="y", which="major", color="#ececec", lw=0.5)
    ax.set_axisbelow(True)


def panel_multisaddle(ax, df: pd.DataFrame) -> None:
    """Mean over seeds of the index-1 saddles found against force calls spent.

    Each policy is one curve through its launches: the mean cumulative force
    calls and the mean cumulative index-1 saddles after each launch, with a
    band of one standard error over the paired seeds. The bracket in each
    legend entry is the mean number of distinct mechanisms per seed.

    The Euclidean dimer from random Cartesian launches and the dimer run in
    the pullback metric, without and with G-orthogonal deflation, are the
    main curves. The Euclidean dimer launched along G^-1-shaped directions is
    drawn thin behind them.
    """
    # (policy, label, colour, line style, main curve)
    spec = [
        ("cartesian_random", "Cartesian, random", GREY, "--", True),
        ("metric_dimer", "metric dimer", SOAP, "-", True),
        (
            "metric_dimer_deflated",
            r"metric dimer + $G_\lambda$-orth. deflation",
            MORSE,
            "-",
            True,
        ),
        ("riemannian_g_inv", r"$G_\lambda^{-1}$-shaped launch", ACE, "-", False),
        (
            "riemannian_deflated",
            r"$G_\lambda^{-1}$-shaped launch + deflation",
            ACE,
            ":",
            False,
        ),
    ]
    df = df.copy()
    df["hit"] = df["is_index1"].astype(str).str.lower().eq("true").astype(int)
    df = df.sort_values(["seed", "policy", "launch_idx"])
    df["cum_hits"] = df.groupby(["seed", "policy"])["hit"].cumsum()
    n_seeds = df["seed"].nunique()
    for key, label, col, ls, main in spec:
        sub = df[df["policy"] == key]
        if sub.empty:
            continue
        calls = sub.pivot(index="launch_idx", columns="seed", values="cum_force_calls")
        hits = sub.pivot(index="launch_idx", columns="seed", values="cum_hits")
        unique = sub.groupby("seed")["cum_unique_mechanisms"].max().mean()
        x = np.concatenate([[0.0], calls.mean(axis=1).to_numpy()]) / 1e3
        y = np.concatenate([[0.0], hits.mean(axis=1).to_numpy()])
        se = np.concatenate(
            [[0.0], hits.std(axis=1, ddof=1).to_numpy() / np.sqrt(hits.shape[1])]
        )
        ax.fill_between(
            x, y - se, y + se, color=col, alpha=0.16 if main else 0.08, lw=0, zorder=1
        )
        ax.plot(
            x,
            y,
            color=col,
            lw=1.4 if main else 0.7,
            ls=ls,
            label=f"{label} ({unique:.1f})",
            zorder=3 if main else 2,
        )
        ax.plot(x[-1], y[-1], "o", ms=3.2 if main else 2.0, color=col, zorder=4)
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    # Below the axes, as in the relaxation panel: no curve can run under it.
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.45, -0.22),
        ncol=2,
        fontsize=5.6,
        frameon=False,
        handlelength=2.2,
        handletextpad=0.4,
        columnspacing=0.8,
        labelspacing=0.3,
        title=f"mean of {n_seeds} seeds (distinct mechanisms)",
        title_fontsize=5.6,
    )
    ax.set_xlabel("cumulative force calls (thousands)")
    ax.set_ylabel("index-1 saddles found")
    ax.set_title("Single-ended search, LJ$_7$", loc="left", fontweight="bold")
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
                "cart_ok": str(c["converged"]).lower() == "true"
                and (r.system, "cartesian_cineb") not in WRONG_SADDLE,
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
    ax.text(
        900,
        56,
        "metric needs\nfewer calls",
        fontsize=5.8,
        color="#4d7fb8",
        ha="right",
        va="bottom",
    )
    for chart, (label, col) in CHART.items():
        sub = rows[rows["chart"] == chart]
        for pot, marker in (("uma", "o"), ("metatomic", "D")):
            s = sub[sub["potential"] == pot]
            ok = s["cart_ok"]
            ax.scatter(
                s.loc[ok, "cart_calls"],
                s.loc[ok, "riem_calls"],
                s=14 if marker == "o" else 11,
                marker=marker,
                color=col,
                edgecolors="white",
                linewidths=0.4,
                zorder=3,
            )
            ax.scatter(
                s.loc[~ok, "cart_calls"],
                s.loc[~ok, "riem_calls"],
                s=14 if marker == "o" else 11,
                marker=marker,
                facecolors="white",
                edgecolors=col,
                linewidths=0.9,
                zorder=3,
            )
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
    ax.set_title("CI-NEB, per task", loc="left", fontweight="bold")
    handles = [
        Line2D([], [], ls="", marker="o", ms=3.8, color=col, label=label)
        for label, col in CHART.values()
    ]
    handles += [
        Line2D([], [], ls="", marker="o", ms=3.8, color=MUTE, label="UMA-S-1.1"),
        Line2D([], [], ls="", marker="D", ms=3.2, color=MUTE, label="PET-MAD"),
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=3.8,
            mfc="white",
            mec=MUTE,
            label="Cartesian band failed",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        fontsize=5.6,
        handletextpad=0.1,
        borderaxespad=0.0,
        labelspacing=0.25,
        ncol=1,
    )


def panel_dolan_more(ax, df: pd.DataFrame) -> None:
    """Dolan--More profile of CI-NEB force calls; a task counts only when the
    concerted saddle is certified."""
    rows = neb_rows(df)
    bench = []
    for r in rows.drop_duplicates("system").itertuples():
        bench.append(
            {
                "set": "all",
                "label": r.system,
                "method": "cartesian",
                "accepted": bool(r.cart_ok),
                "search_calls": r.cart_calls,
            }
        )
    for r in rows.itertuples():
        bench.append(
            {
                "set": "all",
                "label": r.system,
                "method": r.chart,
                "accepted": bool(r.riem_ok),
                "search_calls": r.riem_calls,
            }
        )
    spec = [("cartesian", "Cartesian", GREY, "--")] + [
        (k, lab, col, "-") for k, (lab, col) in CHART.items()
    ]
    report = performance_ratios(bench, "all", [k for k, *_ in spec], "search_calls")
    finite = [v for vals in report["ratios"].values() for v in vals if v is not None]
    upper = max(4.0, max(finite) * 1.1)
    xs = np.unique(np.concatenate([[1.0, upper], finite]))
    for key, label, col, ls in spec:
        vals = np.array([np.inf if v is None else v for v in report["ratios"][key]])
        frac = (vals[:, None] <= xs).mean(axis=0)
        ax.step(
            xs,
            frac,
            where="post",
            color=col,
            ls=ls,
            lw=1.4,
            label=label,
            zorder=3 if key == "soap" else 2,
        )
    ax.set_xscale("log", base=2)
    ax.set_xlim(1.0, upper)
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.0%}"))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}×"))
    ax.set_xlabel(r"force calls relative to the cheapest method, $\tau$")
    ax.set_ylabel("tasks certified within $\\tau$")
    ax.set_title("CI-NEB, Dolan–Moré", loc="left", fontweight="bold")
    ax.grid(axis="y", color="#ececec", lw=0.5)
    ax.set_axisbelow(True)
    direct_labels(ax, side="right")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args()
    csv = args.results / "csv"
    fig, grid = journal_figure(
        NAT_COMP_SCI, "double", nrows=2, ncols=2, height=cm(12.6)
    )
    axes = list(grid.flat)
    panel_rotation(axes[0], pd.read_csv(csv / "rotation_invariance_sweep.csv"))
    panel_multisaddle(axes[1], pd.read_csv(csv / "multisaddle_lj7_seeds.csv"))
    neb = pd.read_csv(csv / "mlip_neb.csv")
    panel_neb_pairs(axes[2], neb)
    panel_dolan_more(axes[3], neb)
    label_panels(axes, journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, args.results / "figures" / "fig_operations.pdf")


if __name__ == "__main__":
    main()
