"""Generate publication vector PDFs using chemparseplot 1.16.0, rgpycrumbs 1.16.1, and readcon.

Every figure follows ISO 128-2:2020 line-weight series and ISO 3098-1:2015 typography
through `chemparseplot.plot.journal` using a Nature Computational Science preset
(single column 8.9 cm, double column 17.8 cm) and the WCAG-verified Ruhi palette:
  1. `fig_descriptor_scaling.pdf`  -- O(N) scaling & analytic Jacobian overhead (direct_labels)
  2. `fig_pullback_conditioning.pdf` -- raw vs scale-normalized Tikhonov conditioning
  3. `fig_neb_comparison.pdf`      -- per-run costs on the model surfaces (only with --paired)
  4. `fig_xtb_reactions.pdf`       -- per-run GFN2-xTB costs (only with --paired)
  5. `fig_xtb_mep_structures.pdf`  -- force-informed Hermite NEB profiles via `plot_neb_profile`
  6. `fig_xtb_wbo_atlas.pdf`       -- vector GFN2-xTB Wiberg Bond Order atlas via `plot_bonding_atlas`
  7. `fig_gpridge_sparse_soap.pdf` -- gpridge sparse active-region SOAP scaling & sparsity
  8. `fig_mlip_baker.pdf`          -- per-run UMA-S-1.1 & PET-MAD Baker costs (only with --paired)

The chart comparisons behind 3, 4 and 8 are quantified by the hierarchical models in
`scripts/stats/` (`fig_stats_small_neb.pdf`, `fig_stats_mlip_bands.pdf`). This script
runs them at the end unless `--no-stats` is given or `Rscript` is not on PATH.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import os
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import readcon

from chemparseplot.plot.benchmark import _plain_log_ticks, _sparse_log_ticks
from chemparseplot.plot.journal import (
    apply_style,
    cm,
    direct_labels,
    journal_figure,
    label_hline,
    label_panels,
    save_figure,
    series_style,
)
from chemparseplot.plot.neb import plot_neb_profile
from chemparseplot.plot.palette import RUHI_CYCLE
from chemparseplot.plot.reaction import (
    align_reaction,
    changed_bonds,
    plot_bonding_atlas,
    read_wbo,
)
from rgpycrumbs.geom._xtb import single_point as xtb_single_point

from figstyle import (
    ACE,
    CHART,
    MORSE,
    NAT_COMP_SCI,
    SOAP,
    SOAP_LIGHT,
    STEINHARDT,
    tidy_atlas,
    zero_based_bonds,
)

TEAL = RUHI_CYCLE[0]
CORAL = "#B8463F"
SLATE = "#4E5D6C"


def plot_descriptor_scaling(df: pd.DataFrame, out_path: Path) -> None:
    fcc = df[df["geometry"] == "fcc_pbc"]
    fig, (ax1, ax2) = journal_figure(
        NAT_COMP_SCI, "double", nrows=1, ncols=2, height=cm(7.2)
    )

    # Label and colour of each descriptor: the chart colours of the other
    # figures, a lighter teal for the second SOAP size.
    label_pretty = {
        ("soap", "n4_l4_rc4.5"): (r"SOAP ($n_{\max}=4$, $l_{\max}=4$)", SOAP),
        ("soap", "n6_l6_rc4.5"): (r"SOAP ($n_{\max}=6$, $l_{\max}=6$)", SOAP_LIGHT),
        ("ace", "n3_l3_rc4.5"): (r"ACE ($n_{\max}=3$, $l_{\max}=3$)", ACE),
        ("steinhardt", "q4q6_rc3.2"): (r"Steinhardt ($q_4$, $q_6$)", STEINHARDT),
    }

    for idx, ((desc, var), grp) in enumerate(fcc.groupby(["descriptor", "variant"])):
        grp = grp.sort_values("n_atoms")
        st = series_style(idx)
        lbl, st["color"] = label_pretty.get((desc, var), (f"{desc} ({var})", st["color"]))
        ax1.loglog(grp["n_atoms"], grp["jac_ms"], label=lbl, **st)
        ax2.semilogx(grp["n_atoms"], grp["jac_over_eval"], label=lbl, **st)

    # O(N) slope reference line in panel a
    ns = np.array([24.0, 260.0])
    ax1.loglog(ns, 0.55 * ns, linestyle="--", color=SLATE, linewidth=0.8, alpha=0.75)
    ax1.text(110.0, 0.55 * 110.0 * 0.62, r"$\propto N$", color=SLATE, fontsize=7.0)

    ax1.set_xlabel("Periodic FCC supercell size $N$ (atoms)")
    ax1.set_ylabel("Eval + analytic Jacobian (ms)")
    ax2.set_xlabel("Periodic FCC supercell size $N$ (atoms)")
    ax2.set_ylabel(r"Overhead ratio $t_{\mathrm{val}+J} / t_{\mathrm{val}}$")

    ref_line = ax2.axhline(1.0, linestyle=":", color=SLATE, linewidth=0.8)
    label_hline(ax2, ref_line, "eval only (1.0×)", color=SLATE)

    for ax in (ax1, ax2):
        ax.set_xlim(14, 560)
        _plain_log_ticks(ax.xaxis, 14, 560)

    ymax_ratio = float(fcc["jac_over_eval"].max())
    ax2.set_ylim(0.92, max(1.6, ymax_ratio * 1.10))
    direct_labels(ax1, side="right")
    direct_labels(ax2, side="right")
    label_panels([ax1, ax2], journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, out_path)
    plt.close(fig)


def plot_pullback_conditioning(
    df: pd.DataFrame, oas: pd.DataFrame, out_path: Path
) -> None:
    fig, (ax1, ax2, ax3) = journal_figure(
        NAT_COMP_SCI, "double", nrows=1, ncols=3, height=cm(6.4)
    )
    # The chart colours of the other figures (figstyle.py). The line type
    # still cycles, so the series stay apart without colour.
    charts = CHART
    for ax, mode, subtitle in zip(
        (ax1, ax2),
        ("raw", "normalized"),
        (r"Raw constant $\lambda$", r"Scale-normalized $\lambda_{\mathrm{eff}}$"),
    ):
        sub = df[(df["system"] == "hcn") & (df["mode"] == mode)]
        for idx, (dname, grp) in enumerate(sub.groupby("descriptor")):
            grp = grp.sort_values("lambda")
            st = series_style(idx)
            label, st["color"] = charts.get(dname, (dname, st["color"]))
            ax.loglog(grp["lambda"], grp["rel_res"], label=label, **st)
        ax.set_xlabel(
            r"Tikhonov damping $\lambda$" if mode == "raw" else r"Dimensionless damping $\lambda$"
        )
        ax.set_ylabel(r"Pullback residual $\|J\Delta x - \Delta p\|_2 / \|\Delta p\|_2$")
        ax.set_title(subtitle)
        ax.set_xlim(5e-7, 3e0)
        direct_labels(ax, side="right")

    # The OAS weight on every image of the converged UMA-S-1.1 bands, against
    # the size of the molecule. The charts are offset sideways so that they
    # do not overprint, and the clip at 1 is the Euclidean limit of the band.
    sub = oas[oas["system"].str.startswith("uma_") & ~oas["system"].str.endswith("_rot30")]
    sizes = sorted(sub["n_atoms"].unique())
    place = {n: i for i, n in enumerate(sizes)}
    for idx, dname in enumerate(["soap", "ace", "morse_pair"]):
        grp = sub[sub["descriptor"] == dname]
        label, colour = charts[dname]
        x = grp["n_atoms"].map(place) + (idx - 1) * 0.22
        ax3.plot(
            x,
            grp["rho_oas"],
            ls="",
            marker="o^D"[idx],
            ms=2.6,
            mfc="white",
            mec=colour,
            mew=0.7,
            label=label,
        )
    ax3.axhline(1.0, color="#8A8A8A", lw=0.8, ls="--", zorder=1)
    ax3.set_xticks(range(len(sizes)))
    ax3.set_xticklabels([str(n) for n in sizes])
    ax3.set_xlabel("Atoms in the molecule")
    ax3.set_ylabel(r"OAS weight $\rho_{\mathrm{OAS}}$ per image")
    ax3.set_ylim(0.0, 1.08)
    ax3.set_title("Shrinkage on the bands")
    ax3.legend(frameon=False, fontsize=6.0, loc="lower left")

    label_panels([ax1, ax2, ax3], journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, out_path)
    plt.close(fig)


def plot_neb_comparison(df: pd.DataFrame, out_path: Path) -> None:
    """Horizontal paired cost comparison keeping non-converged runs explicitly visible."""
    systems = [
        ("hcn", "HCN isomerization"),
        ("lj7_clean", r"Wales $\mathrm{LJ}_7$ ($0^\circ$)"),
        ("lj7_rot15", r"Wales $\mathrm{LJ}_7$ ($15^\circ$)"),
        ("lj7_rot45", r"Wales $\mathrm{LJ}_7$ ($45^\circ$)"),
        ("cu100_hop", r"$\mathrm{Cu}(100)$ slab hop"),
    ]
    systems = [(k, v) for k, v in systems if k in set(df["system"])]
    fig, axes_grid = journal_figure(
        NAT_COMP_SCI, "double", nrows=2, ncols=3, height=cm(10.8)
    )
    axes_all = list(np.asarray(axes_grid).ravel())
    active_axes = axes_all[: len(systems)]

    desc_names = {
        "none": "Cartesian",
        "soap": "SOAP",
        "ace": "ACE",
        "morse_pair": "Morse-pair",
        "inv_dist": "InvDist",
    }

    for ax, (sys_key, sys_title) in zip(active_axes, systems):
        sub = df[(df["system"] == sys_key) & (df["optimizer"] == "lbfgs")].copy()
        labels = []
        for r in sub.itertuples():
            base = desc_names.get(r.descriptor, r.descriptor)
            if r.init_kind == "morse_geo":
                base = f"{base} (geo)"
            labels.append(base)

        y = np.arange(len(sub))[::-1]
        cart_rows = sub[sub["method"] == "cartesian_cineb"]
        cart_calls = float(cart_rows.iloc[0]["force_calls"]) if not cart_rows.empty else None
        if cart_calls is not None:
            ax.axvline(cart_calls, linestyle="--", color=SLATE, linewidth=0.8, zorder=1)

        lo = max(35.0, float(sub["force_calls"].min()) * 0.60)
        hi = float(sub["force_calls"].max()) * 1.60
        for yi, r in zip(y, sub.itertuples()):
            calls = float(r.force_calls)
            if r.method == "cartesian_cineb":
                color = SLATE
            elif r.converged:
                color = TEAL
            else:
                color = CORAL
            ax.hlines(yi, lo, calls, color=color, linewidth=1.3, alpha=0.72, zorder=2)
            if r.converged:
                ax.scatter([calls], [yi], color=color, s=28, edgecolor="white", linewidth=0.5, zorder=4)
            else:
                ax.scatter([calls], [yi], color=color, marker="x", s=34, linewidth=1.3, zorder=4)

        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        if np.log10(hi / lo) < 0.7:
            from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

            cands = [t for t in (50, 100, 200, 500, 1000, 2000, 3000, 5000, 6000, 8000, 10000, 15000) if lo <= t <= hi]
            if len(cands) > 3:
                cands = [cands[0], cands[len(cands) // 2], cands[-1]]
            ax.xaxis.set_major_locator(FixedLocator(cands))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
        else:
            _sparse_log_ticks(ax.xaxis, lo, hi, minimum=3)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_title(sys_title)
        ax.set_xlabel("Force evaluations")
        ax.grid(axis="x", alpha=0.22, linewidth=0.4)

    handles = [
        Line2D([0], [0], marker="o", linestyle="none", color=TEAL, markersize=5.5, label="Riemannian converged"),
        Line2D([0], [0], marker="o", linestyle="none", color=SLATE, markersize=5.5, label="Cartesian converged"),
        Line2D([0], [0], marker="x", linestyle="none", color=CORAL, markersize=6, label="Did not converge (cap)"),
        Line2D([0], [0], linestyle="--", color=SLATE, linewidth=0.9, label="Cartesian baseline"),
    ]
    for extra in axes_all[len(systems) :]:
        extra.set_axis_off()
    if len(axes_all) > len(systems):
        axes_all[len(systems)].legend(handles=handles, loc="center", frameon=False)
    label_panels(active_axes, journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, out_path)
    plt.close(fig)


def plot_xtb_reactions(df: pd.DataFrame, out_path: Path) -> None:
    """Paired GFN2-xTB cost & speedup lollipop chart with failures kept visible."""
    panels = [
        ("xtb_hcn", r"$\mathrm{HCN \leftrightarrow HNC}$ ($0^\circ$)"),
        ("xtb_hcn_rot30", r"$\mathrm{HCN \leftrightarrow HNC}$ ($30^\circ$ rot.)"),
        ("xtb_vinyl_alcohol", r"$\mathrm{CH_2{=}CHOH \leftrightarrow CH_3CHO}$ ($0^\circ$)"),
        ("xtb_vinyl_alcohol_rot30", r"$\mathrm{CH_2{=}CHOH \leftrightarrow CH_3CHO}$ ($30^\circ$ rot.)"),
    ]
    fig, axes = journal_figure(
        NAT_COMP_SCI, "double", nrows=2, ncols=2, height=cm(9.4)
    )
    axes_flat = list(np.asarray(axes).ravel())
    desc_names = {
        "none": "Cartesian CI-NEB",
        "soap": "Riemannian SOAP",
        "ace": "Riemannian ACE",
        "morse_pair": "Riemannian Morse-pair",
    }

    for ax, (sys_key, title) in zip(axes_flat, panels):
        sub = df[df["system"] == sys_key].copy()
        cart_row = sub[sub["method"] == "cartesian_cineb"].iloc[0]
        cart_calls = float(cart_row["force_calls"])
        cart_conv = bool(cart_row["converged"])

        y = np.arange(len(sub))[::-1]
        ax.axvline(cart_calls, linestyle="--", color=SLATE, linewidth=0.85, zorder=1)
        lo = min(90.0, float(sub["force_calls"].min()) * 0.65)
        hi = float(sub["force_calls"].max()) * 1.95

        for yi, r in zip(y, sub.itertuples()):
            calls = float(r.force_calls)
            is_cart = r.method == "cartesian_cineb"
            color = SLATE if is_cart else (TEAL if r.converged else CORAL)
            ax.hlines(yi, lo, calls, color=color, linewidth=1.6, alpha=0.85, zorder=2)
            if r.converged:
                ax.scatter([calls], [yi], color=color, s=34, edgecolor="white", linewidth=0.6, zorder=4)
            else:
                ax.scatter([calls], [yi], color=CORAL, marker="x", s=40, linewidth=1.4, zorder=4)

            if is_cart:
                annot = f"{calls:.0f}" + (" (DNC)" if not cart_conv else "")
            else:
                ratio = cart_calls / calls
                annot = f"{calls:.0f} ({ratio:.1f}×)"
            ax.text(
                calls * 1.08,
                yi,
                annot,
                va="center",
                ha="left",
                fontsize=6.8,
                fontweight="bold" if not is_cart else "normal",
                color=CORAL if (is_cart and not cart_conv) else "#1C2421",
            )

        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        _plain_log_ticks(ax.xaxis, lo, hi)
        ax.set_yticks(y)
        ax.set_yticklabels([desc_names.get(r.descriptor, r.descriptor) for r in sub.itertuples()])
        ax.set_title(title)
        ax.set_xlabel("GFN2-xTB force evaluations")
        ax.grid(axis="x", alpha=0.22, linewidth=0.4)

    label_panels(axes_flat, journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, out_path)
    plt.close(fig)


def _read_con_frames_safe(con_path: Path) -> list[dict]:
    """Read canonical `.con` via readcon (handles zero-cell molecular frames cleanly)."""
    from ase import Atoms

    raw_frames = readcon.read_con(str(con_path))
    out = []
    for fr in raw_frames:
        symbols = list(fr.symbols)
        pos = np.asarray(fr.coords_array(), dtype=float)
        atoms = Atoms(symbols=symbols, positions=pos, pbc=False)
        energy = float(fr.energy) if fr.energy is not None else float("nan")
        forces = np.asarray(fr.forces_array(), dtype=float) if fr.has_forces else np.zeros_like(pos)
        out.append({"atoms": atoms, "energy": energy, "positions": pos, "forces": forces})
    return out


def _con_path_profile(con_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read canonical `.con` via readcon and return (arc_length_A, rel_energy_eV, f_para)."""
    frames = _read_con_frames_safe(con_path)
    energies = np.array([f["energy"] for f in frames], dtype=float)
    energies -= energies[0]
    pos = np.array([f["positions"] for f in frames], dtype=float)
    forces = np.array([f["forces"] for f in frames], dtype=float)

    n = len(frames)
    ds = np.zeros(n, dtype=float)
    for i in range(1, n):
        ds[i] = float(np.linalg.norm(pos[i] - pos[i - 1]))
    rc = np.cumsum(ds)

    # Project atomic forces onto finite-difference path tangent for exact Hermite slope
    f_para = np.zeros(n, dtype=float)
    for i in range(n):
        if i == 0:
            t = pos[1] - pos[0]
        elif i == n - 1:
            t = pos[-1] - pos[-2]
        else:
            t = pos[i + 1] - pos[i - 1]
        tn = float(np.linalg.norm(t))
        if tn > 1e-12:
            f_para[i] = float(np.sum(forces[i] * (t / tn)))
    return rc, energies, f_para


def plot_xtb_mep_profiles(paths_dir: Path, out_path: Path) -> None:
    """Force-informed Hermite spline NEB profiles using chemparseplot.plot.neb.plot_neb_profile."""
    specs = [
        (
            r"GFN2-xTB: $\mathrm{HCN \leftrightarrow HNC}$",
            paths_dir / "xtb_hcn_soap_lbfgs_arc.con",
            paths_dir / "xtb_hcn_morse_pair_lbfgs_arc.con",
        ),
        (
            r"GFN2-xTB: $\mathrm{CH_2{=}CHOH \leftrightarrow CH_3CHO}$",
            paths_dir / "xtb_vinyl_alcohol_soap_lbfgs_linear.con",
            paths_dir / "xtb_vinyl_alcohol_morse_pair_lbfgs_linear.con",
        ),
    ]
    fig, (ax1, ax2) = journal_figure(
        NAT_COMP_SCI, "double", nrows=1, ncols=2, height=cm(7.2)
    )

    for ax, (title, soap_con, morse_con) in zip((ax1, ax2), specs):
        rc_s, e_s, f_s = _con_path_profile(soap_con)
        plot_neb_profile(
            rc_s,
            e_s,
            f_s,
            ax=ax,
            journal=NAT_COMP_SCI,
            method="hermite",
            color=SOAP,
            label=None,
            energy_unit="eV",
            xlabel=r"Cumulative path length ($\mathrm{\AA}$)",
            barrier=True,
        )
        if morse_con.exists():
            rc_m, e_m, _ = _con_path_profile(morse_con)
            ax.scatter(
                rc_m,
                e_m,
                facecolors="none",
                edgecolors=MORSE,
                s=30,
                linewidths=1.0,
                zorder=6,
                label="Morse-pair images",
            )
        ax.set_title(title)
        handles = [
            Line2D([0], [0], color=SOAP, marker="o", markersize=4.5, markeredgecolor="white", linewidth=1.6, label="SOAP Hermite MEP"),
            Line2D([0], [0], linestyle="none", marker="o", markersize=5.0, markerfacecolor="none", markeredgecolor=MORSE, markeredgewidth=1.0, label="Morse-pair images"),
        ]
        ax.legend(handles=handles, frameon=False, loc="lower center")

    label_panels([ax1, ax2], journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, out_path)
    plt.close(fig)


def _cached_xtb_wbo(atoms, cache_dir: Path, xtb_bin: str) -> dict[tuple[int, int], float]:
    """Compute or load cached GFN2-xTB Wiberg bond orders via rgpycrumbs."""
    plain = atoms.copy()
    plain.calc = None
    digest = hashlib.sha256(
        np.round(plain.positions, 6).tobytes() + plain.numbers.tobytes()
    ).hexdigest()[:16]
    workdir = cache_dir / digest
    wbo_file = workdir / "wbo"
    if not wbo_file.exists():
        xtb_single_point(
            plain, workdir, charge=0, multiplicity=1, executable=xtb_bin, density=False
        )
    return read_wbo(wbo_file, len(plain))


def plot_xtb_wbo_atlas(paths_dir: Path, cache_dir: Path, xtb_bin: str, out_path: Path) -> None:
    """Publication 100% vector GFN2-xTB Wiberg Bond Order atlas via chemparseplot.plot.reaction."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    reaction_specs = [
        (
            "HCN \u2192 HNC isomerization (GFN2-xTB)",
            paths_dir / "xtb_hcn_soap_lbfgs_arc.con",
            paths_dir / "xtb_hcn_morse_pair_lbfgs_arc.con",
            None,
        ),
        (
            "Vinyl alcohol \u2192 acetaldehyde tautomerization (GFN2-xTB)",
            paths_dir / "xtb_vinyl_alcohol_soap_lbfgs_linear.con",
            paths_dir / "xtb_vinyl_alcohol_morse_pair_lbfgs_linear.con",
            None,
        ),
    ]

    cases = []
    for title, soap_con, morse_con, explicit_bonds in reaction_specs:
        soap_frames = _read_con_frames_safe(soap_con)
        morse_frames = _read_con_frames_safe(morse_con)

        e_soap = np.array([f["energy"] for f in soap_frames])
        e_morse = np.array([f["energy"] for f in morse_frames])
        ts_soap = int(np.argmax(e_soap))
        ts_morse = int(np.argmax(e_morse))

        raw_states = [
            ("Reactant", soap_frames[0]["atoms"], 0.0),
            ("Riemannian SOAP TS", soap_frames[ts_soap]["atoms"], e_soap[ts_soap] - e_soap[0]),
            ("Product", soap_frames[-1]["atoms"], e_soap[-1] - e_soap[0]),
            ("Riemannian Morse-pair TS", morse_frames[ts_morse]["atoms"], e_morse[ts_morse] - e_morse[0]),
        ]
        # Mass-weighted Kabsch alignment keeps heavy-atom frame fixed so migrating H is unmistakable
        aligned = align_reaction([s[1] for s in raw_states], reference=1, weights="mass")
        pairs = explicit_bonds or changed_bonds(aligned[0], aligned[2], limit=2)

        states = []
        for (st_title, _, de_ev), frame in zip(raw_states, aligned, strict=True):
            wbo = _cached_xtb_wbo(frame, cache_dir, xtb_bin)
            labels, bonds = zero_based_bonds(frame, pairs, wbo)
            states.append(
                {
                    "title": st_title,
                    "labels": labels,
                    "subtitle": f"\u0394E = {de_ev:+.3f} eV" if de_ev != 0.0 else "\u0394E = 0.000 eV",
                    "symbols": frame.get_chemical_symbols(),
                    "positions": frame.positions.copy(),
                    "bond_orders": wbo,
                    "bonds": bonds,
                }
            )
        cases.append({"title": title, "states": states})

    fig = plot_bonding_atlas(
        cases,
        width=NAT_COMP_SCI.width("double"),
        cmap="ruhi_bond_order",
        vmax=3.0,
        title_size=8.5,
        header_size=7.5,
        note_size=6.5,
        highlight_column=1,
        highlight_color=SOAP,
    )
    tidy_atlas(fig, cases)
    save_figure(fig, out_path)
    plt.close(fig)


def plot_gpridge_sparse_soap(df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = journal_figure(
        NAT_COMP_SCI, "double", nrows=1, ncols=2, height=cm(7.0)
    )
    for idx, (frac, grp) in enumerate(df.groupby("active_frac")):
        grp = grp.sort_values("n_atoms")
        st = series_style(idx)
        lbl = f"active {int(round(frac * 100))}%"
        ax1.loglog(grp["n_atoms"], grp["sparse_env_ms"], label=lbl, **st)
        ax2.semilogx(grp["n_atoms"], 100.0 * grp["sparsity_ratio"], label=lbl, **st)

    ax1.set_xlabel("Total slab atoms $N$")
    ax1.set_ylabel("Sparse SOAP + Jacobian (ms)")
    ax2.set_xlabel("Total slab atoms $N$")
    ax2.set_ylabel("Stored Jacobian entries (% of dense)")
    for ax in (ax1, ax2):
        ax.set_xlim(28, 340)
        _plain_log_ticks(ax.xaxis, 28, 340)
    ax2.set_ylim(10, 108)
    direct_labels(ax1, side="right")
    direct_labels(ax2, side="right")
    label_panels([ax1, ax2], journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, out_path)
    plt.close(fig)


def plot_mlip_baker(df: pd.DataFrame, out_path: Path) -> None:
    """Paired UMA-S-1.1 & Metatomic PET-MAD v1.5.0 Baker reaction sweep (78 runs)."""
    tasks = [
        ("01_hcn", r"01 HCN ($0^\circ$)"),
        ("01_hcn_rot30", r"01 HCN ($30^\circ$)"),
        ("03_h2co", r"03 $\mathrm{H_2CO}$ ($0^\circ$)"),
        ("03_h2co_rot30", r"03 $\mathrm{H_2CO}$ ($30^\circ$)"),
        ("14_vinyl_alcohol", r"14 Vinyl alc. ($0^\circ$)"),
        ("14_vinyl_alcohol_rot30", r"14 Vinyl alc. ($30^\circ$)"),
        ("19_hnccs", r"19 HNCCS"),
        ("09_parentdielsalder", r"09 Diels–Alder (16 at.)"),
        ("17_claisen", r"17 Claisen (14 at.)"),
    ]
    engines = [
        ("uma", "UMA-S-1.1 (OMol AOTInductor)"),
        ("metatomic", "Metatomic (PET-MAD s v1.5.0)"),
    ]

    fig, (ax_l, ax_r) = journal_figure(
        NAT_COMP_SCI, "double", nrows=1, ncols=2, height=cm(10.8)
    )
    gold = RUHI_CYCLE[2] if len(RUHI_CYCLE) > 2 else "#C88A2B"
    indigo = RUHI_CYCLE[1] if len(RUHI_CYCLE) > 1 else "#3B5B92"

    offsets = {
        ("cartesian_cineb", "none"): +0.22,
        ("cartesian_kabsch", "none"): +0.22,
        ("descriptor_cineb", "soap"): +0.06,
        ("descriptor_cineb", "morse_pair"): -0.09,
        ("descriptor_cineb", "ace"): -0.24,
    }
    styles = {
        ("cartesian_cineb", "none"): (SLATE, "o", 30),
        ("cartesian_kabsch", "none"): (CORAL, "x", 32),
        ("descriptor_cineb", "soap"): (TEAL, "o", 30),
        ("descriptor_cineb", "morse_pair"): (gold, "s", 26),
        ("descriptor_cineb", "ace"): (indigo, "^", 28),
    }

    y_base = np.arange(len(tasks))[::-1].astype(float)
    lo, hi = 65.0, 5200.0

    for ax, (eng_prefix, eng_title) in zip((ax_l, ax_r), engines):
        for idx, (task_key, _) in enumerate(tasks):
            yi = y_base[idx]
            if idx % 2 == 1:
                ax.axhspan(yi - 0.48, yi + 0.48, color="#F3F5F4", zorder=0)

            sys_name = f"{eng_prefix}_{task_key}"
            sub = df[df["system"] == sys_name]
            if sub.empty:
                continue

            # Draw connecting span from best converged Riemannian to Cartesian baseline
            cart_rows = sub[sub["method"] == "cartesian_cineb"]
            riem_conv = sub[(sub["method"] == "descriptor_cineb") & (sub["converged"] == True)]  # noqa: E712
            if not cart_rows.empty and not riem_conv.empty:
                c_calls = float(cart_rows.iloc[0]["force_calls"])
                best_r = float(riem_conv["force_calls"].min())
                ax.plot(
                    [best_r, c_calls],
                    [yi, yi],
                    color="#BFC8C4",
                    linewidth=1.1,
                    zorder=1,
                )

            for r in sub.itertuples():
                key = (r.method, r.descriptor)
                dy = offsets.get(key, 0.0)
                color, marker, sz = styles.get(key, (SLATE, "o", 26))
                calls = float(r.force_calls)
                is_spurious = (sys_name == "uma_17_claisen") and (r.method == "cartesian_cineb")
                if not bool(r.converged):
                    ax.scatter(
                        [calls],
                        [yi + dy],
                        color=CORAL,
                        marker="x",
                        s=34,
                        linewidth=1.25,
                        zorder=5,
                    )
                elif is_spurious:
                    ax.scatter(
                        [calls],
                        [yi + dy],
                        facecolors="white",
                        edgecolors=CORAL,
                        marker="D",
                        s=32,
                        linewidth=1.2,
                        zorder=5,
                    )
                    ax.text(
                        calls * 1.12,
                        yi + dy,
                        "spurious TS",
                        va="center",
                        ha="left",
                        fontsize=5.8,
                        color=CORAL,
                        fontweight="bold",
                    )
                else:
                    ax.scatter(
                        [calls],
                        [yi + dy],
                        color=color,
                        marker=marker,
                        s=sz,
                        edgecolor="white",
                        linewidth=0.45,
                        zorder=4,
                    )

        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        _plain_log_ticks(ax.xaxis, lo, hi)
        ax.set_ylim(-0.6, len(tasks) - 0.4)
        ax.set_yticks(y_base)
        ax.set_title(eng_title)
        ax.set_xlabel("MLIP force evaluations (log scale)")
        ax.grid(axis="x", alpha=0.22, linewidth=0.4)

    ax_l.set_yticklabels([lbl for _, lbl in tasks])
    ax_r.set_yticklabels([])

    handles = [
        Line2D([0], [0], marker="o", linestyle="none", color=TEAL, markersize=5.2, label="Riemannian SOAP"),
        Line2D([0], [0], marker="s", linestyle="none", color=gold, markersize=4.8, label="Riemannian Morse-pair"),
        Line2D([0], [0], marker="^", linestyle="none", color=indigo, markersize=5.2, label="Riemannian ACE"),
        Line2D([0], [0], marker="o", linestyle="none", color=SLATE, markersize=5.2, label="Cartesian CI-NEB"),
        Line2D([0], [0], marker="D", linestyle="none", markerfacecolor="white", markeredgecolor=CORAL, markersize=5.0, label="Spurious saddle"),
        Line2D([0], [0], marker="x", linestyle="none", color=CORAL, markersize=5.5, label="Did not converge (incl. Kabsch 0/6)"),
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=6.6,
        columnspacing=1.1,
        handletextpad=0.4,
    )
    label_panels([ax_l, ax_r], journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, out_path)
    plt.close(fig)

BENCH_LOCK = Path(__file__).resolve().parents[1] / "bench" / "Cargo.lock"


def locked_version(lock: Path, name: str) -> str:
    """Version of package `name` in the bench crate's Cargo.lock."""
    m = re.search(rf'\[\[package\]\]\nname = "{re.escape(name)}"\nversion = "([^"]+)"', lock.read_text())
    if m is None:
        raise RuntimeError(f"{name} not in {lock}")
    return m.group(1)


def write_macros(
    summary: dict,
    scaling: pd.DataFrame,
    xtb: pd.DataFrame,
    mlip: pd.DataFrame | None,
    paths_dir: Path,
    out_path: Path,
) -> None:
    total_con = len(list(paths_dir.glob("*.con"))) if paths_dir.exists() else summary["readcon_con_files"]
    lines = [
        "% Auto-generated by scripts/generate_figures.py -- do not edit manually",
        f"\\newcommand{{\\RgsaddleVersion}}{{{locked_version(BENCH_LOCK, 'rgsaddle')}}}",
        f"\\newcommand{{\\RgdescVersion}}{{{locked_version(BENCH_LOCK, 'rgdesc-core')}}}",
        f"\\newcommand{{\\WorstFdJacErr}}{{{summary['worst_fd_jacobian_error']:.2e}}}",
        f"\\newcommand{{\\WorstInvErr}}{{{summary['worst_e3_permutation_invariance_error']:.2e}}}",
        f"\\newcommand{{\\ReadconConFiles}}{{{summary['readcon_con_files']}}}",
        f"\\newcommand{{\\TotalConFiles}}{{{total_con}}}",
        f"\\newcommand{{\\ReadconWorstErr}}{{{summary['readcon_worst_roundtrip_err']:.2e}}}",
        f"\\newcommand{{\\NebTotalRuns}}{{{summary['neb_total_runs']}}}",
        f"\\newcommand{{\\NebConvergedRuns}}{{{summary['neb_converged_runs']}}}",
        f"\\newcommand{{\\NebErrors}}{{{summary['neb_errors']}}}",
        f"\\newcommand{{\\XtbTotalRuns}}{{{summary['xtb_total_runs']}}}",
        f"\\newcommand{{\\XtbConvergedRuns}}{{{summary['xtb_converged_runs']}}}",
        f"\\newcommand{{\\GpridgeMinSparsityPct}}{{{int(1000.0 * summary['gpridge_min_sparsity_ratio']) / 10:.1f}}}",
    ]
    soap320 = scaling[
        (scaling["descriptor"] == "soap")
        & (scaling["variant"] == "n4_l4_rc4.5")
        & (scaling["n_atoms"] == 320)
    ]
    if not soap320.empty:
        row = soap320.iloc[0]
        lines.append(f"\\newcommand{{\\SoapThreeTwentyEvalMs}}{{{row['eval_ms']:.1f}}}")
        lines.append(f"\\newcommand{{\\SoapThreeTwentyJacMs}}{{{row['jac_ms']:.1f}}}")
        lines.append(f"\\newcommand{{\\SoapThreeTwentyOverhead}}{{{row['jac_over_eval']:.2f}}}")

    def _xtb_val(sys_name: str, desc: str, col: str) -> float | None:
        sub = xtb[(xtb["system"] == sys_name) & (xtb["descriptor"] == desc)]
        return float(sub.iloc[0][col]) if not sub.empty else None

    xtb_map = [
        ("XtbHcnCartCalls", "xtb_hcn", "none", "force_calls", "{:.0f}"),
        ("XtbHcnSoapCalls", "xtb_hcn", "soap", "force_calls", "{:.0f}"),
        ("XtbHcnAceCalls", "xtb_hcn", "ace", "force_calls", "{:.0f}"),
        ("XtbHcnMorseCalls", "xtb_hcn", "morse_pair", "force_calls", "{:.0f}"),
        ("XtbHcnRotCartCalls", "xtb_hcn_rot30", "none", "force_calls", "{:.0f}"),
        ("XtbHcnRotSoapCalls", "xtb_hcn_rot30", "soap", "force_calls", "{:.0f}"),
        ("XtbHcnRotAceCalls", "xtb_hcn_rot30", "ace", "force_calls", "{:.0f}"),
        ("XtbHcnRotMorseCalls", "xtb_hcn_rot30", "morse_pair", "force_calls", "{:.0f}"),
        ("XtbHcnBarrier", "xtb_hcn", "soap", "barrier", "{:.3f}"),
        ("XtbVinylCartCalls", "xtb_vinyl_alcohol", "none", "force_calls", "{:.0f}"),
        ("XtbVinylSoapCalls", "xtb_vinyl_alcohol", "soap", "force_calls", "{:.0f}"),
        ("XtbVinylMorseCalls", "xtb_vinyl_alcohol", "morse_pair", "force_calls", "{:.0f}"),
        ("XtbVinylRotCartCalls", "xtb_vinyl_alcohol_rot30", "none", "force_calls", "{:.0f}"),
        ("XtbVinylRotSoapCalls", "xtb_vinyl_alcohol_rot30", "soap", "force_calls", "{:.0f}"),
        ("XtbVinylRotMorseCalls", "xtb_vinyl_alcohol_rot30", "morse_pair", "force_calls", "{:.0f}"),
        ("XtbVinylBarrier", "xtb_vinyl_alcohol", "soap", "barrier", "{:.3f}"),
    ]
    for macro, sname, desc, col, fmt in xtb_map:
        v = _xtb_val(sname, desc, col)
        if v is not None:
            lines.append(f"\\newcommand{{\\{macro}}}{{{fmt.format(v)}}}")

    if mlip is not None and not mlip.empty:
        lines.append(f"\\newcommand{{\\MlipTotalRuns}}{{{len(mlip)}}}")
        cart_sub = mlip[mlip["method"] == "cartesian_cineb"]
        kabsch_sub = mlip[mlip["method"] == "cartesian_kabsch"]
        riem_sub = mlip[mlip["method"] == "descriptor_cineb"]
        meta_riem = riem_sub[riem_sub["system"].str.startswith("metatomic_")]
        lines.append(f"\\newcommand{{\\MlipCartConv}}{{{int(cart_sub['converged'].sum())}}}")
        lines.append(f"\\newcommand{{\\MlipCartTotal}}{{{len(cart_sub)}}}")
        lines.append(f"\\newcommand{{\\MlipKabschConv}}{{{int(kabsch_sub['converged'].sum())}}}")
        lines.append(f"\\newcommand{{\\MlipKabschTotal}}{{{len(kabsch_sub)}}}")
        lines.append(f"\\newcommand{{\\MlipRiemConv}}{{{int(riem_sub['converged'].sum())}}}")
        lines.append(f"\\newcommand{{\\MlipRiemTotal}}{{{len(riem_sub)}}}")
        lines.append(f"\\newcommand{{\\MlipMetaRiemConv}}{{{int(meta_riem['converged'].sum())}}}")
        lines.append(f"\\newcommand{{\\MlipMetaRiemTotal}}{{{len(meta_riem)}}}")

        def _mlip_val(sys_name: str, method: str, desc: str, col: str) -> float | None:
            sub = mlip[
                (mlip["system"] == sys_name)
                & (mlip["method"] == method)
                & (mlip["descriptor"] == desc)
            ]
            return float(sub.iloc[0][col]) if not sub.empty else None

        mlip_map = [
            ("UmaHcnCartCalls", "uma_01_hcn", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("UmaHcnSoapCalls", "uma_01_hcn", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("UmaHcnAceCalls", "uma_01_hcn", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("UmaHcnMorseCalls", "uma_01_hcn", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("UmaHcnRotCartCalls", "uma_01_hcn_rot30", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("UmaHcnRotSoapCalls", "uma_01_hcn_rot30", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("UmaHcnRotAceCalls", "uma_01_hcn_rot30", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("UmaHcnRotMorseCalls", "uma_01_hcn_rot30", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("UmaHcnBarrier", "uma_01_hcn", "descriptor_cineb", "soap", "barrier", "{:.3f}"),
            ("UmaHtwoCoCartCalls", "uma_03_h2co", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("UmaHtwoCoSoapCalls", "uma_03_h2co", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("UmaHtwoCoAceCalls", "uma_03_h2co", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("UmaHtwoCoMorseCalls", "uma_03_h2co", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("UmaHtwoCoRotCartCalls", "uma_03_h2co_rot30", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("UmaHtwoCoRotSoapCalls", "uma_03_h2co_rot30", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("UmaHtwoCoRotAceCalls", "uma_03_h2co_rot30", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("UmaHtwoCoRotMorseCalls", "uma_03_h2co_rot30", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("UmaHtwoCoBarrier", "uma_03_h2co", "descriptor_cineb", "soap", "barrier", "{:.3f}"),
            ("UmaVinylCartCalls", "uma_14_vinyl_alcohol", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("UmaVinylSoapCalls", "uma_14_vinyl_alcohol", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("UmaVinylAceCalls", "uma_14_vinyl_alcohol", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("UmaVinylMorseCalls", "uma_14_vinyl_alcohol", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("UmaVinylRotCartCalls", "uma_14_vinyl_alcohol_rot30", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("UmaVinylRotSoapCalls", "uma_14_vinyl_alcohol_rot30", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("UmaVinylRotAceCalls", "uma_14_vinyl_alcohol_rot30", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("UmaVinylRotMorseCalls", "uma_14_vinyl_alcohol_rot30", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("UmaVinylBarrier", "uma_14_vinyl_alcohol", "descriptor_cineb", "soap", "barrier", "{:.3f}"),
            ("UmaHnccsCartCalls", "uma_19_hnccs", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("UmaHnccsSoapCalls", "uma_19_hnccs", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("UmaHnccsAceCalls", "uma_19_hnccs", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("UmaHnccsMorseCalls", "uma_19_hnccs", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("UmaHnccsBarrier", "uma_19_hnccs", "descriptor_cineb", "soap", "barrier", "{:.3f}"),
            ("UmaDaCartCalls", "uma_09_parentdielsalder", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("UmaDaSoapCalls", "uma_09_parentdielsalder", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("UmaDaAceCalls", "uma_09_parentdielsalder", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("UmaDaMorseCalls", "uma_09_parentdielsalder", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("UmaDaBarrier", "uma_09_parentdielsalder", "descriptor_cineb", "soap", "barrier", "{:.3f}"),
            ("UmaClaisenCartCalls", "uma_17_claisen", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("UmaClaisenCartBarrier", "uma_17_claisen", "cartesian_cineb", "none", "barrier", "{:.3f}"),
            ("UmaClaisenSoapCalls", "uma_17_claisen", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("UmaClaisenAceCalls", "uma_17_claisen", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("UmaClaisenMorseCalls", "uma_17_claisen", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("UmaClaisenSoapBarrier", "uma_17_claisen", "descriptor_cineb", "soap", "barrier", "{:.3f}"),
            ("MetaHcnCartCalls", "metatomic_01_hcn", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("MetaHcnSoapCalls", "metatomic_01_hcn", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("MetaHcnAceCalls", "metatomic_01_hcn", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("MetaHcnMorseCalls", "metatomic_01_hcn", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("MetaHcnRotCartCalls", "metatomic_01_hcn_rot30", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("MetaHcnRotSoapCalls", "metatomic_01_hcn_rot30", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("MetaHcnRotAceCalls", "metatomic_01_hcn_rot30", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("MetaHcnRotMorseCalls", "metatomic_01_hcn_rot30", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("MetaHcnBarrier", "metatomic_01_hcn", "descriptor_cineb", "morse_pair", "barrier", "{:.3f}"),
            ("MetaHtwoCoCartCalls", "metatomic_03_h2co", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("MetaHtwoCoSoapCalls", "metatomic_03_h2co", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("MetaHtwoCoAceCalls", "metatomic_03_h2co", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("MetaHtwoCoMorseCalls", "metatomic_03_h2co", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("MetaHtwoCoRotCartCalls", "metatomic_03_h2co_rot30", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("MetaHtwoCoRotSoapCalls", "metatomic_03_h2co_rot30", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("MetaHtwoCoRotAceCalls", "metatomic_03_h2co_rot30", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("MetaHtwoCoRotMorseCalls", "metatomic_03_h2co_rot30", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("MetaHtwoCoBarrier", "metatomic_03_h2co", "descriptor_cineb", "morse_pair", "barrier", "{:.3f}"),
            ("MetaVinylCartCalls", "metatomic_14_vinyl_alcohol", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("MetaVinylSoapCalls", "metatomic_14_vinyl_alcohol", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("MetaVinylAceCalls", "metatomic_14_vinyl_alcohol", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("MetaVinylMorseCalls", "metatomic_14_vinyl_alcohol", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("MetaVinylRotCartCalls", "metatomic_14_vinyl_alcohol_rot30", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("MetaVinylRotSoapCalls", "metatomic_14_vinyl_alcohol_rot30", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("MetaVinylRotAceCalls", "metatomic_14_vinyl_alcohol_rot30", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("MetaVinylRotMorseCalls", "metatomic_14_vinyl_alcohol_rot30", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("MetaVinylBarrier", "metatomic_14_vinyl_alcohol", "descriptor_cineb", "soap", "barrier", "{:.3f}"),
            ("MetaHnccsCartCalls", "metatomic_19_hnccs", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("MetaHnccsSoapCalls", "metatomic_19_hnccs", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("MetaHnccsAceCalls", "metatomic_19_hnccs", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("MetaHnccsMorseCalls", "metatomic_19_hnccs", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("MetaHnccsBarrier", "metatomic_19_hnccs", "descriptor_cineb", "morse_pair", "barrier", "{:.3f}"),
            ("MetaDaCartCalls", "metatomic_09_parentdielsalder", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("MetaDaSoapCalls", "metatomic_09_parentdielsalder", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("MetaDaAceCalls", "metatomic_09_parentdielsalder", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("MetaDaMorseCalls", "metatomic_09_parentdielsalder", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("MetaDaBarrier", "metatomic_09_parentdielsalder", "descriptor_cineb", "soap", "barrier", "{:.3f}"),
            ("MetaClaisenCartCalls", "metatomic_17_claisen", "cartesian_cineb", "none", "force_calls", "{:.0f}"),
            ("MetaClaisenSoapCalls", "metatomic_17_claisen", "descriptor_cineb", "soap", "force_calls", "{:.0f}"),
            ("MetaClaisenAceCalls", "metatomic_17_claisen", "descriptor_cineb", "ace", "force_calls", "{:.0f}"),
            ("MetaClaisenMorseCalls", "metatomic_17_claisen", "descriptor_cineb", "morse_pair", "force_calls", "{:.0f}"),
            ("MetaClaisenBarrier", "metatomic_17_claisen", "descriptor_cineb", "soap", "barrier", "{:.3f}"),
        ]
        for desc_k, dpref in [("soap", "MlipSoap"), ("ace", "MlipAce"), ("morse_pair", "MlipMorse")]:
            dsub = riem_sub[riem_sub["descriptor"] == desc_k]
            if not dsub.empty:
                lines.append(f"\\newcommand{{\\{dpref}MedCalls}}{{{float(dsub['force_calls'].median()):.0f}}}")
                lines.append(f"\\newcommand{{\\{dpref}TotCalls}}{{{int(dsub['force_calls'].sum())}}}")
        lines.append(f"\\newcommand{{\\MlipCartMedCalls}}{{{float(cart_sub['force_calls'].median()):.0f}}}")
        lines.append(f"\\newcommand{{\\MlipCartTotCalls}}{{{int(cart_sub['force_calls'].sum())}}}")
        for macro, sname, method, desc, col, fmt in mlip_map:
            v = _mlip_val(sname, method, desc, col)
            if v is not None:
                lines.append(f"\\newcommand{{\\{macro}}}{{{fmt.format(v)}}}")

    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument(
        "--xtb",
        default=os.environ.get("XTB_BIN", "xtb"),
        help="xtb executable (name on PATH or path) for Wiberg bond-order single points",
    )
    parser.add_argument(
        "--paired",
        action="store_true",
        help="also draw the per-run cost charts (fig_neb_comparison, fig_xtb_reactions, fig_mlip_baker)",
    )
    parser.add_argument(
        "--no-stats",
        action="store_true",
        help="skip the hierarchical models in scripts/stats (fig_stats_*.pdf, stats_macros.tex)",
    )
    args = parser.parse_args()

    apply_style(NAT_COMP_SCI)

    csv_dir = args.results / "csv"
    fig_dir = args.results / "figures"
    paths_dir = args.results / "paths"
    wbo_cache = args.results / "checks" / "wbo_cache"
    fig_dir.mkdir(parents=True, exist_ok=True)

    scaling = pd.read_csv(csv_dir / "descriptor_scaling.csv")
    pullback = pd.read_csv(csv_dir / "pullback_conditioning.csv")
    neb = pd.read_csv(csv_dir / "neb_comparison.csv")
    gpr = pd.read_csv(csv_dir / "gpridge_sparse_soap.csv")
    xtb = pd.read_csv(csv_dir / "xtb_neb.csv")
    mlip_csv = csv_dir / "mlip_neb.csv"
    mlip = pd.read_csv(mlip_csv) if mlip_csv.exists() else None
    summary = json.loads((args.results / "checks" / "phase1_summary.json").read_text())

    plot_descriptor_scaling(scaling, fig_dir / "fig_descriptor_scaling.pdf")
    plot_pullback_conditioning(
        pullback,
        pd.read_csv(csv_dir / "oas_profile.csv"),
        fig_dir / "fig_pullback_conditioning.pdf",
    )
    if args.paired:
        plot_neb_comparison(neb, fig_dir / "fig_neb_comparison.pdf")
        plot_xtb_reactions(xtb, fig_dir / "fig_xtb_reactions.pdf")
    plot_xtb_mep_profiles(paths_dir, fig_dir / "fig_xtb_mep_structures.pdf")
    plot_xtb_wbo_atlas(paths_dir, wbo_cache, args.xtb, fig_dir / "fig_xtb_wbo_atlas.pdf")
    plot_gpridge_sparse_soap(gpr, fig_dir / "fig_gpridge_sparse_soap.pdf")
    if mlip is not None and args.paired:
        plot_mlip_baker(mlip, fig_dir / "fig_mlip_baker.pdf")
    write_macros(summary, scaling, xtb, mlip, paths_dir, args.results / "macros.tex")
    print(f"Wrote chemparseplot vector PDFs + WBO atlas and macros to {args.results}")
    if not args.no_stats:
        run_stats(args.results)


def run_stats(results: Path) -> None:
    """Fit the brms models and draw fig_stats_*.pdf; refits only when data or formulas change."""
    rscript = shutil.which("Rscript")
    if rscript is None:
        print("Rscript not on PATH; skipping scripts/stats (fig_stats_*.pdf keep their committed state)")
        return
    root = results.resolve().parent
    runner = Path(__file__).resolve().parent / "stats" / "run_all.R"
    subprocess.run([rscript, str(runner), str(root), os.environ.get("STATS_PARALLEL", "4")], check=True)


if __name__ == "__main__":
    main()
