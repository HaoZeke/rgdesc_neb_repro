"""One metric across the operations on a PES, from the archived records.

Panels, each comparing the Euclidean (Cartesian) metric with the descriptor
pullback metric on the same tasks:

  a  CI-NEB force calls against a rigid rotation of the product endpoint
     (results/csv/rotation_invariance_sweep.csv)
  b  single-ended multi-saddle search on LJ7: index-1 saddles found against
     cumulative force calls, mean over paired seeds (results/csv/multisaddle_lj7_seeds.csv)
  c  OCI-NEB: per-task force calls with the hand-off measured in the Euclidean
     metric and in the metric of the band (results/csv/mlip_ocineb.csv)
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
    cm,
    direct_labels,
    journal_figure,
    label_panels,
    save_figure,
)
from matplotlib.ticker import FuncFormatter

from figstyle import (
    CARTESIAN,
    INK,
    KABSCH,
    MORSE,
    MULTISADDLE_POLICIES,
    NAT_COMP_SCI,
    SOAP,
)
from figstyle import CHART as FIG_CHART

# Cartesian/Euclidean is the neutral reference; the three charts carry the
# first three slots of a colour-vision-checked categorical palette.
GREY = CARTESIAN
MUTE = KABSCH
CHART = {key: FIG_CHART[key] for key in ("soap", "ace", "morse_pair")}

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
    spec = MULTISADDLE_POLICIES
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


TASK_NAMES = {
    "01_hcn": "HCN",
    "03_h2co": "H$_2$CO",
    "09_parentdielsalder": "Diels–Alder",
    "14_vinyl_alcohol": "vinyl alcohol",
    "17_claisen": "Claisen",
    "19_hnccs": "HNCCS",
}
POTENTIAL_NAMES = {"uma": "UMA", "metatomic": "PET-MAD"}
OCINEB_ARMS = {
    "cartesian_ocineb": ("Cartesian", "o"),
    "riemannian_soap_ocineb": ("SOAP band, Euclidean hand-off", "^"),
    "riemannian_soap_metric_ocineb": ("SOAP band, metric hand-off", "o"),
    "riemannian_soap_cineb": ("SOAP band, CI-NEB", "D"),
}
# A run counts when it converges to an index-1 point within this of the task
# reference, the median barrier of the metric hand-off arms.
OCINEB_BARRIER_TOL = 0.05


def task_label(system: str) -> str:
    pot, rest = system.split("_", 1)
    rot = rest.endswith("_rot30")
    name = TASK_NAMES[rest.removesuffix("_rot30")]
    return f"{name}{', 30°' if rot else ''} · {POTENTIAL_NAMES[pot]}"


def panel_ocineb(ax, df: pd.DataFrame, neb: pd.DataFrame) -> None:
    """Force calls of OCI-NEB per task, by where the hand-off is measured.

    The SOAP CI-NEB band of `neb` is drawn on the same rows for reference.

    A filled marker certifies the reference saddle of the task and an open
    one does not, drawn at the calls the run used.
    """
    cineb = neb[(neb["method"] == "descriptor_cineb") & (neb["descriptor"] == "soap")]
    df = pd.concat(
        [df, cineb.assign(method="riemannian_soap_cineb")], ignore_index=True
    )
    df = df.assign(
        ok=(df["converged"].astype(str).str.lower() == "true")
        & (pd.to_numeric(df["saddle_index"], errors="coerce") == 1)
    )
    metric = df[df["method"].str.endswith("_metric_ocineb") & df["ok"]]
    ref = metric.groupby("system")["barrier"].median()
    df = df[df["method"].isin(OCINEB_ARMS)].copy()
    df["ok"] &= (df["barrier"] - df["system"].map(ref)).abs() <= OCINEB_BARRIER_TOL
    order = (
        df[df["method"] == "riemannian_soap_metric_ocineb"]
        .sort_values("force_calls")["system"]
        .tolist()
    )
    soap = CHART["soap"][1]
    colours = {
        "cartesian_ocineb": GREY,
        "riemannian_soap_ocineb": soap,
        "riemannian_soap_metric_ocineb": soap,
        "riemannian_soap_cineb": soap,
    }
    for yi, system in enumerate(order):
        sub = df[df["system"] == system]
        ax.plot(
            [sub["force_calls"].min(), sub["force_calls"].max()],
            [yi, yi],
            color="#dcdcdc",
            lw=0.8,
            zorder=1,
        )
        for r in sub.itertuples():
            _, marker = OCINEB_ARMS[r.method]
            col = colours[r.method]
            ax.plot(
                r.force_calls,
                yi,
                ls="",
                marker=marker,
                ms={"o": 4.0, "^": 3.6, "D": 3.0}[marker],
                mfc=col if r.ok else "white",
                mec=col,
                mew=0.9,
                zorder=3 if r.method.endswith("_metric_ocineb") else 2,
            )
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([task_label(s) for s in order], fontsize=5.2)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xscale("log")
    plain_log(ax)
    ax.set_xlabel("force calls")
    ax.set_title("OCI-NEB hand-off", loc="left", fontweight="bold")
    handles = [
        Line2D([], [], ls="", marker=marker, ms=3.8, color=colours[method], label=label)
        for method, (label, marker) in OCINEB_ARMS.items()
    ]
    handles.append(
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=3.8,
            mfc="white",
            mec=INK,
            mew=0.9,
            label="reference saddle not certified",
        )
    )
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.4, -0.2),
        ncol=2,
        fontsize=5.6,
        handletextpad=0.2,
        columnspacing=0.8,
    )
    ax.grid(axis="x", which="major", color="#ececec", lw=0.5)
    ax.set_axisbelow(True)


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
    panel_ocineb(axes[2], pd.read_csv(csv / "mlip_ocineb.csv"), neb)
    panel_dolan_more(axes[3], neb)
    label_panels(axes, journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, args.results / "figures" / "fig_operations.pdf")


if __name__ == "__main__":
    main()
