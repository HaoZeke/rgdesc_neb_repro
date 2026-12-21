"""Advanced publication figures powered by chemparseplot 1.16.0, rgpycrumbs 1.16.1,
xyzrender 0.3.8, and readcon.

Produces five high-impact figures for the Riemannian descriptor-space NEB paper,
SI, slides, and A0 poster:
  1. `fig_benchmark_profiles.pdf`     -- Dolan-More performance profiles & acceptance curves
                                         via `chemparseplot.plot.benchmark` across Cartesian CI-NEB,
                                         Cartesian OCI-NEB, Riemannian CI-NEB, Riemannian OCI-NEB,
                                         and GPRidge v1.1.1 on UMA-S-1.1 & Metatomic PET-MAD v1.5.0.
  2. `fig_mlip_claisen_strip.pdf`     -- Force-informed Hermite NEB profiles paired with
                                         Paton-style `xyzrender` molecular structure strips
                                         via `chemparseplot.plot.neb.{plot_neb_profile, plot_structure_strip}`
                                         on 14-atom UMA Claisen & 16-atom UMA Diels-Alder.
  3. `fig_claisen_landscape.pdf`      -- 2D gradient-informed Matern reaction-valley PES landscapes
                                         via `chemparseplot.plot.neb.plot_landscape_surface` &
                                         `chemparseplot.plot.surrogate.rmsd_gradients` overlaying
                                         Cartesian CI-NEB, Riemannian SOAP CI-NEB, and OCI-NEB paths.
  4. `fig_mlip_bonding_atlas.pdf`     -- 100% vector molecular bonding atlas via
                                         `chemparseplot.plot.reaction.plot_bonding_atlas`
                                         exposing the spurious 2.264 eV Cartesian Claisen geometry
                                         against the true concerted 1.342 eV Riemannian SOAP TS.
  5. `fig_ocineb_gpridge_ladder.pdf`  -- 4-tier transition-state search cost ladder (Cartesian CI-NEB ->
                                         Riemannian SOAP CI-NEB -> OCI-NEB -> GPRidge v1.1.1),
                                         OCI-NEB hand-off phase ledger, and `gpr_optim` sparse SOAP
                                         active-region Jacobian scaling.

The per-reaction panels that used to sit beside the Dolan-More profiles in
`fig_rgmin_relax.pdf` and `fig_tangent_ablation.pdf` are replaced by the
hierarchical-model figures `fig_stats_rgmin.pdf` and `fig_stats_tangent.pdf`
(`scripts/stats/`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from dataclasses import replace

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.collections import Collection
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import readcon
from ase import Atoms
from ase.data import covalent_radii

from chemparseplot.parse.benchmark import performance_ratios
from chemparseplot.plot.benchmark import _plain_log_ticks
from chemparseplot.plot.journal import (
    apply_style,
    cm,
    direct_labels,
    journal_figure,
    label_panels,
    save_figure,
    series_style,
)
from chemparseplot.plot.neb import (
    compute_projection_basis,
    landscape_colorbar,
    plot_landscape_surface,
    plot_neb_profile,
    plot_structure_strip,
    project_to_sd,
)
from chemparseplot.plot.neb_map import MapReference, fit_neb_map, plot_neb_map
from chemparseplot.plot.palette import RUHI_COLORS, RUHI_CYCLE
from chemparseplot.plot.reaction import (
    align_reaction,
    changed_bonds,
    plot_bonding_atlas,
)
from chemparseplot.plot.surrogate import rmsd_gradients

from figstyle import (
    ACE,
    CARTESIAN,
    MORSE,
    MULTISADDLE_POLICIES,
    NAT_COMP_SCI,
    SANS,
    SOAP,
    tidy_atlas,
    zero_based_bonds,
)

TEAL = RUHI_CYCLE[0]  # #006655 / Ruhi primary teal
INDIGO = RUHI_CYCLE[1] if len(RUHI_CYCLE) > 1 else "#3B5B92"
AMBER = RUHI_CYCLE[2] if len(RUHI_CYCLE) > 2 else "#C88A2B"
CORAL = "#B8463F"
SLATE = "#4E5D6C"
COPPER = "#C45C28"
STEEL = "#1C2528"


def _read_con(path: Path) -> list[dict]:
    frames = readcon.read_con(str(path))
    out = []
    for fr in frames:
        pos = np.asarray(fr.coords_array(), dtype=float)
        forces = (
            np.asarray(fr.forces_array(), dtype=float)
            if fr.has_forces
            else np.zeros_like(pos)
        )
        out.append(
            {
                "atoms": Atoms(symbols=list(fr.symbols), positions=pos, pbc=False),
                "energy": float(fr.energy) if fr.energy is not None else float("nan"),
                "positions": pos,
                "forces": forces,
            }
        )
    return out


def _con_profile(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Atoms]]:
    frames = _read_con(path)
    energies = np.array([f["energy"] for f in frames], dtype=float)
    energies -= energies[0]
    pos = np.array([f["positions"] for f in frames], dtype=float)
    forces = np.array([f["forces"] for f in frames], dtype=float)
    n = len(frames)
    ds = np.zeros(n, dtype=float)
    for i in range(1, n):
        ds[i] = float(np.linalg.norm(pos[i] - pos[i - 1]))
    rc = np.cumsum(ds)
    f_para = np.zeros(n, dtype=float)
    for i in range(n):
        t = (
            pos[1] - pos[0]
            if i == 0
            else (pos[-1] - pos[-2] if i == n - 1 else pos[i + 1] - pos[i - 1])
        )
        tn = float(np.linalg.norm(t))
        if tn > 1e-12:
            f_para[i] = float(np.sum(forces[i] * (t / tn)))
    return rc, energies, f_para, [f["atoms"] for f in frames]


def _pauling_bond_orders(atoms: Atoms) -> dict[tuple[int, int], float]:
    """Pauling covalent bond-order index n_ij = exp((r0 - r_ij)/0.37) for vector bonding atlas."""
    pos = atoms.positions
    nums = atoms.get_atomic_numbers()
    n = len(atoms)
    bo: dict[tuple[int, int], float] = {}
    for i in range(n):
        ri = covalent_radii[nums[i]]
        for j in range(i + 1, n):
            rj = covalent_radii[nums[j]]
            d = float(np.linalg.norm(pos[i] - pos[j]))
            r0 = ri + rj
            if d < r0 + 1.05:
                val = float(np.clip(np.exp((r0 - d) / 0.37), 0.0, 3.0))
                if val >= 0.08:
                    bo[(i + 1, j + 1)] = val
    return bo


# =============================================================================
# Figure A: Dolan-More Performance Profiles & Acceptance Curves (chemparseplot.benchmark)
# =============================================================================
def plot_benchmark_profiles(
    mlip: pd.DataFrame,
    ocineb: pd.DataFrame | None,
    gpridge: pd.DataFrame | None,
    out_path: Path,
) -> None:
    """Dolan-More performance profiles & cactus acceptance curves across all Baker MLIP methods."""
    # Build unified benchmark rows adhering to chemparseplot.parse.benchmark schema.
    # For UMA Claisen, Cartesian CI-NEB converges to a spurious 2.264 eV flat point -> accepted=False!
    rows: list[dict] = []

    def _is_true_ts(
        sys_name: str, method_key: str, converged: bool, barrier: float
    ) -> bool:
        if not converged:
            return False
        if sys_name == "uma_17_claisen" and barrier > 1.80:
            return False
        return True

    for panel_tag, prefix in (("uma", "uma_"), ("metatomic", "metatomic_")):
        sub_m = mlip[mlip["system"].str.startswith(prefix)]
        systems = sorted(sub_m["system"].unique())
        for sys_name in systems:
            lbl = sys_name[len(prefix) :]
            for r in sub_m[sub_m["system"] == sys_name].itertuples():
                if r.method == "cartesian_kabsch":
                    continue
                if r.method == "cartesian_cineb":
                    mkey = "cart_cineb"
                else:
                    mkey = f"riem_{r.descriptor}"
                rows.append(
                    {
                        "set": panel_tag,
                        "label": lbl,
                        "method": mkey,
                        "accepted": _is_true_ts(
                            sys_name, mkey, bool(r.converged), float(r.barrier)
                        ),
                        "search_calls": float(r.force_calls),
                        "search_wall_s": float(r.wall_ms) * 1e-3,
                    }
                )
        if ocineb is not None and not ocineb.empty:
            sub_o = ocineb[ocineb["system"].str.startswith(prefix)]
            for sys_name in systems:
                lbl = sys_name[len(prefix) :]
                for orig, mkey in (
                    ("cartesian_ocineb", "cart_ocineb"),
                    ("riemannian_soap_ocineb", "riem_soap_ocineb"),
                ):
                    hit = sub_o[
                        (sub_o["system"] == sys_name) & (sub_o["method"] == orig)
                    ]
                    if not hit.empty:
                        r = hit.iloc[0]
                        rows.append(
                            {
                                "set": panel_tag,
                                "label": lbl,
                                "method": mkey,
                                "accepted": _is_true_ts(
                                    sys_name,
                                    mkey,
                                    bool(r["converged"]),
                                    float(r["barrier"]),
                                ),
                                "search_calls": float(r["force_calls"]),
                                "search_wall_s": float(r["wall_ms"]) * 1e-3,
                            }
                        )

    methods_meta = [
        ("riem_soap", "Riemannian SOAP CI-NEB", TEAL, "-", 2.1),
        ("riem_morse_pair", "Riemannian Morse-pair CI-NEB", AMBER, "-", 1.55),
        ("riem_ace", "Riemannian ACE CI-NEB", INDIGO, "-", 1.55),
        ("riem_soap_ocineb", "Riemannian SOAP + OCI-NEB", COPPER, "-.", 1.95),
        ("cart_ocineb", "Cartesian OCI-NEB", "#6A4C93", ":", 1.75),
        ("cart_cineb", "Cartesian CI-NEB", SLATE, "--", 1.65),
    ]

    fig, axes = journal_figure(
        NAT_COMP_SCI, "double", nrows=2, ncols=2, height=cm(11.6)
    )
    panel_specs = [
        ("uma", "UMA-S-1.1 (OMol)"),
        ("metatomic", "PET-MAD v1.5.0"),
    ]

    legend_handles = {}
    for row_i, (panel_tag, panel_title) in enumerate(panel_specs):
        present = [
            m
            for m, *_ in methods_meta
            if any(r["set"] == panel_tag and r["method"] == m for r in rows)
        ]
        # Left column: Dolan-More performance profile on force calls
        ax_dm = axes[row_i, 0]
        rep = performance_ratios(rows, panel_tag, present, "search_calls")
        finite = [v for vals in rep["ratios"].values() for v in vals if v is not None]
        upper = max(4.0, max(finite, default=2.0) * 1.15)
        xs = np.array(sorted({1.0, upper, *finite}))

        # Right column: Cactus cumulative acceptance curve vs force calls
        ax_ac = axes[row_i, 1]
        all_calls = [
            r["search_calls"]
            for r in rows
            if r["set"] == panel_tag and r["accepted"] and r["method"] in present
        ]
        max_c = max(all_calls, default=1500.0) * 1.15
        min_c = max(15.0, min(all_calls, default=100.0) * 0.75)

        for mkey, mlabel, mcol, mls, mlw in methods_meta:
            if mkey not in present:
                continue
            vals = np.array([np.inf if v is None else v for v in rep["ratios"][mkey]])
            frac = (vals[:, None] <= xs).mean(axis=0)
            (ln,) = ax_dm.step(
                xs,
                frac,
                where="post",
                color=mcol,
                linestyle=mls,
                linewidth=mlw,
                label=mlabel,
                zorder=4 if mkey in ("riem_soap", "riem_soap_ocineb") else 2,
            )
            legend_handles[mkey] = ln

            # Acceptance curve
            m_rows = [r for r in rows if r["set"] == panel_tag and r["method"] == mkey]
            n_tot = len(m_rows)
            acc_calls = sorted(r["search_calls"] for r in m_rows if r["accepted"])
            cx = [min_c] + acc_calls + [max_c]
            cy = (
                [0.0]
                + [(k + 1) / n_tot for k in range(len(acc_calls))]
                + [len(acc_calls) / n_tot]
            )
            ax_ac.step(
                cx,
                cy,
                where="post",
                color=mcol,
                linestyle=mls,
                linewidth=mlw,
                zorder=4 if mkey in ("riem_soap", "riem_soap_ocineb") else 2,
            )

        # Overlay GPRidge v1.1.1 frontier on the UMA acceptance curve (aligned 6/6 Baker reactions!)
        if panel_tag == "uma" and gpridge is not None and not gpridge.empty:
            foc = gpridge[gpridge["in_focal6"] == True]  # noqa: E712
            if not foc.empty:
                g_calls = sorted(foc["search_calls_median"].astype(float).tolist())
                n_g = len(g_calls)
                gx = [min(min_c, g_calls[0] * 0.8)] + g_calls + [max_c]
                gy = [0.0] + [(k + 1) / n_g for k in range(n_g)] + [1.0]
                (gln,) = ax_ac.step(
                    gx,
                    gy,
                    where="post",
                    color=STEEL,
                    linestyle="-",
                    linewidth=2.2,
                    label="GPRidge v1.1.1 (6/6 aligned UMA)",
                    zorder=5,
                )
                legend_handles["gpridge"] = gln
                ax_ac.annotate(
                    "GPRidge v1.1.1\n(24–44 calls, 6/6)",
                    xy=(g_calls[-1], 1.0),
                    xytext=(g_calls[-1] * 1.45, 0.72),
                    fontsize=6.2,
                    color=STEEL,
                    fontweight="bold",
                    arrowprops={"arrowstyle": "->", "color": STEEL, "lw": 0.75},
                )
                min_c = min(min_c, g_calls[0] * 0.75)

        ax_dm.set_xscale("log", base=2)
        ax_dm.set_xlim(1.0, upper)
        ax_dm.set_ylim(-0.03, 1.06)
        ax_dm.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax_dm.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}×"))
        ax_dm.set_title(f"{panel_title}: Dolan–Moré")
        ax_dm.set_ylabel("Certified TS fraction")
        ax_dm.set_xlabel(r"Cost factor $\tau$ relative to best method")
        ax_dm.grid(True, alpha=0.22, linewidth=0.4)

        ax_ac.set_xscale("log")
        ax_ac.set_xlim(min_c, max_c)
        if panel_tag == "metatomic":
            ax_ac.set_xticks([150, 250, 400, 600, 1000])
            ax_ac.xaxis.set_major_formatter(
                FuncFormatter(lambda v, _p: f"{int(round(v))}")
            )
            ax_ac.xaxis.set_minor_formatter(FuncFormatter(lambda _v, _p: ""))
        else:
            _plain_log_ticks(ax_ac.xaxis, min_c, max_c)
        ax_ac.set_ylim(-0.03, 1.06)
        ax_ac.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax_ac.set_title(f"{panel_title}: Acceptance")
        ax_ac.set_ylabel("Certified TS fraction")
        ax_ac.set_xlabel("MLIP force evaluations (log scale)")
        ax_ac.grid(True, alpha=0.22, linewidth=0.4)

    ordered_keys = [m for m, *_ in methods_meta if m in legend_handles]
    if "gpridge" in legend_handles:
        ordered_keys.append("gpridge")
    fig.legend(
        handles=[legend_handles[k] for k in ordered_keys],
        loc="outside upper center",
        ncol=4,
        frameon=False,
        fontsize=6.4,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    label_panels(list(axes.flat), journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, out_path)
    plt.close(fig)


# =============================================================================
# Figure B: Hermite MEP Profile + Paton xyzrender Structure Strip
# =============================================================================
def plot_mlip_claisen_strip(paths_dir: Path, out_path: Path) -> None:
    """Force-informed Hermite NEB profiles paired with Paton-style xyzrender molecular strips."""
    cl_soap = paths_dir / "uma_17_claisen_soap_lbfgs_idpp.con"
    cl_cart = paths_dir / "uma_17_claisen_cartesian_cineb_idpp.con"
    da_soap = paths_dir / "uma_09_parentdielsalder_soap_lbfgs_idpp.con"
    da_cart = paths_dir / "uma_09_parentdielsalder_cartesian_cineb_idpp.con"
    da_oci = paths_dir / "uma_09_parentdielsalder_riemannian_soap_ocineb_idpp.con"

    fig = plt.figure(
        figsize=(NAT_COMP_SCI.width("double"), cm(11.8)), layout="constrained"
    )
    gs = GridSpec(
        2, 2, figure=fig, height_ratios=[1.55, 0.95], hspace=0.14, wspace=0.16
    )

    # --- Left column: 14-atom UMA Claisen Rearrangement ---
    ax_p1 = fig.add_subplot(gs[0, 0])
    ax_s1 = fig.add_subplot(gs[1, 0])
    rc_s, e_s, f_s, atoms_s = _con_profile(cl_soap)
    rc_c, e_c, f_c, atoms_c = _con_profile(cl_cart)
    plot_neb_profile(
        rc_s,
        e_s,
        f_s,
        ax=ax_p1,
        journal=NAT_COMP_SCI,
        method="hermite",
        color=TEAL,
        label=None,
        energy_unit="eV",
        xlabel=r"Cumulative path length ($\mathrm{\AA}$)",
        barrier=False,
    )
    # Overlay spurious Cartesian CI-NEB Hermite profile
    plot_neb_profile(
        rc_c,
        e_c,
        f_c,
        ax=ax_p1,
        journal=NAT_COMP_SCI,
        method="hermite",
        color=CORAL,
        label=None,
        energy_unit="eV",
        xlabel=r"Cumulative path length ($\mathrm{\AA}$)",
        barrier=False,
    )
    ts_s = int(np.argmax(e_s))
    ts_c = int(np.argmax(e_c))
    ax_p1.annotate(
        f"Riem. SOAP TS\n{e_s[ts_s]:.3f} eV ($\\lambda_0=-16.65$)",
        xy=(rc_s[ts_s], e_s[ts_s]),
        xytext=(rc_s[ts_s] + 0.55, e_s[ts_s] + 0.35),
        fontsize=6.2,
        color=TEAL,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 0.8},
    )
    ax_p1.annotate(
        f"Cart. spurious TS\n{e_c[ts_c]:.3f} eV ($\\lambda_0=-0.012$)",
        xy=(rc_c[ts_c], e_c[ts_c]),
        xytext=(rc_c[ts_c] * 0.45, e_c[ts_c] + 0.12),
        fontsize=6.2,
        color=CORAL,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 0.8},
    )
    ax_p1.set_title(r"UMA-S-1.1 Claisen rearrangement ($\mathrm{C_5H_8O}$, 14 atoms)")
    ax_p1.set_ylim(-1.15, 2.75)

    strip1_atoms = [atoms_s[0], atoms_s[ts_s], atoms_c[ts_c], atoms_s[-1]]
    strip1_labels = [
        "Reactant\n0.00 eV",
        f"SOAP TS\n+{e_s[ts_s]:.2f} eV",
        f"Cart. spurious\n+{e_c[ts_c]:.2f} eV",
        f"Product\n{e_s[-1]:+.2f} eV",
    ]
    plot_structure_strip(
        ax_s1,
        strip1_atoms,
        labels=strip1_labels,
        xyzrender_config="paton",
        rotation="15x,20y,0z",
        zoom=0.30,
        show_dividers=True,
        label_fontsize=6.2,
    )

    # --- Right column: 16-atom UMA Parent Diels-Alder ---
    ax_p2 = fig.add_subplot(gs[0, 1])
    ax_s2 = fig.add_subplot(gs[1, 1])
    rc_ds, e_ds, f_ds, atoms_ds = _con_profile(da_soap)
    rc_dc, e_dc, f_dc, atoms_dc = _con_profile(da_cart)
    plot_neb_profile(
        rc_ds,
        e_ds,
        f_ds,
        ax=ax_p2,
        journal=NAT_COMP_SCI,
        method="hermite",
        color=TEAL,
        label=None,
        energy_unit="eV",
        xlabel=r"Cumulative path length ($\mathrm{\AA}$)",
        barrier=True,
    )
    ax_p2.scatter(
        rc_dc,
        e_dc,
        facecolors="none",
        edgecolors=SLATE,
        s=26,
        linewidths=0.95,
        zorder=6,
        label="Cartesian CI-NEB",
    )
    handles_r = [
        Line2D(
            [0],
            [0],
            color=TEAL,
            marker="o",
            markersize=4.5,
            linewidth=1.6,
            label="Riem. SOAP CI-NEB",
        ),
        Line2D(
            [0],
            [0],
            linestyle="none",
            marker="o",
            markersize=4.8,
            markerfacecolor="none",
            markeredgecolor=SLATE,
            label="Cartesian CI-NEB",
        ),
    ]
    if da_oci.exists():
        rc_do, e_do, _, _ = _con_profile(da_oci)
        ax_p2.scatter(
            rc_do,
            e_do,
            color=COPPER,
            marker="^",
            s=28,
            edgecolor="white",
            linewidth=0.4,
            zorder=7,
            label="Riem. SOAP + OCI-NEB",
        )
        handles_r.append(
            Line2D(
                [0],
                [0],
                linestyle="none",
                marker="^",
                markersize=5.0,
                color=COPPER,
                label="Riem. SOAP + OCI-NEB (204 calls)",
            )
        )
    ax_p2.legend(handles=handles_r, frameon=False, loc="lower left", fontsize=6.0)
    ax_p2.set_title(r"UMA-S-1.1 Parent Diels–Alder ($\mathrm{C_6H_{10}}$, 16 atoms)")

    ts_ds = int(np.argmax(e_ds))
    strip2_atoms = [
        atoms_ds[0],
        atoms_ds[max(1, ts_ds - 1)],
        atoms_ds[ts_ds],
        atoms_ds[-1],
    ]
    strip2_labels = [
        "Diene + Dienophile\n0.00 eV",
        f"Pre-TS\n+{e_ds[max(1, ts_ds - 1)]:.2f} eV",
        f"Concerted TS\n+{e_ds[ts_ds]:.2f} eV",
        f"Cyclohexene\n{e_ds[-1]:+.2f} eV",
    ]
    plot_structure_strip(
        ax_s2,
        strip2_atoms,
        labels=strip2_labels,
        xyzrender_config="paton",
        rotation="25x,-15y,0z",
        zoom=0.29,
        show_dividers=True,
        label_fontsize=6.2,
    )

    label_panels([ax_p1, ax_p2], journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, out_path)
    plt.close(fig)


# The map plate is laid out by the plotting library on a canvas of 13.6 in
# with type sized for that canvas. It is brought to the double-column width
# here: lengths scale with the canvas, type scales less so that it stays
# readable at the printed size.
MAP_TEXT_SCALE = 0.58
MAP_TITLE_PT = 10.0
# Field shown within this distance (angstrom, in the plane of the map) of a
# sampled image, and coloured over the energy range of the drawn band widened
# by this fraction on each side. Farther out the fit extrapolates.
MAP_SUPPORT_RADIUS = 0.3
MAP_ENERGY_MARGIN = 0.15


def _plate_to_column(fig, width: float) -> None:
    """Scale a finished map plate to ``width`` inches, with a sans-serif face."""
    g = width / fig.get_figwidth()
    ts = MAP_TEXT_SCALE
    # Legend sizes are fixed when a legend is made: take them down, scale the
    # rest, and make them again in the smaller type.
    keys = []
    for leg in list(fig.legends):
        box = leg.get_bbox_to_anchor()
        anchor = tuple(fig.transFigure.inverted().transform((box.x0, box.y0)))
        handles = list(leg.legend_handles)
        labels = [t.get_text() for t in leg.get_texts()]
        keys.append(
            (handles, labels, anchor, leg._ncols, leg._fontsize, leg.prop.get_weight())
        )
        leg.remove()
    for text in list(fig.findobj(Text)):
        content = text.get_text()
        if "samples   /" in content:
            text.remove()
            continue
        if text.get_fontsize() > 20:  # the plate title
            text.set_fontsize(MAP_TITLE_PT)
        else:
            text.set_fontsize(text.get_fontsize() * ts)
        text.set_fontfamily(SANS)
    for line in fig.findobj(Line2D):
        line.set_linewidth(line.get_linewidth() * g)
        line.set_markersize(line.get_markersize() * g)
        line.set_markeredgewidth(line.get_markeredgewidth() * g)
    for coll in fig.findobj(Collection):
        coll.set_linewidths(np.asarray(coll.get_linewidths(), dtype=float) * g)
        sizes = getattr(coll, "get_sizes", lambda: ())()
        if len(sizes):
            coll.set_sizes(np.asarray(sizes, dtype=float) * g * g)
    for artist in fig.findobj(lambda a: bool(a.get_path_effects())):
        scaled = []
        for effect in artist.get_path_effects():
            gc = dict(getattr(effect, "_gc", {}))
            if "linewidth" in gc:
                gc["linewidth"] *= g
                scaled.append(patheffects.withStroke(**gc))
            else:
                scaled.append(effect)
        artist.set_path_effects(scaled)
    for ax in fig.axes:
        ticks = ax.xaxis.get_ticklabels()
        if ticks and ax.name == "3d":
            ax.tick_params(axis="both", labelsize=ticks[0].get_fontsize())
            # The energy label of the relief grows relative to the canvas:
            # move the relief in from the right edge to keep it on the page.
            box = ax.get_position()
            ax.set_position([box.x0 - 0.03, box.y0, box.width, box.height])
            ax.zaxis.labelpad = 0
        elif ticks:
            ax.tick_params(
                axis="both",
                labelsize=ticks[0].get_fontsize(),
                length=3 * g,
                width=0.7 * g,
                pad=4 * g,
            )
        for spine in ax.spines.values():
            spine.set_linewidth(spine.get_linewidth() * g)
    fig.set_size_inches(width, fig.get_figheight() * g)
    for handles, labels, anchor, ncol, size, weight in keys:
        for handle in handles:
            handle.set_linewidth(handle.get_linewidth() * ts)
            handle.set_markersize(handle.get_markersize() * ts)
            handle.set_markeredgewidth(handle.get_markeredgewidth() * ts)
        key = len(handles) > 1
        long = max(len(label) for label in labels) > 24
        fig.legend(
            handles=handles,
            labels=labels,
            loc="center",
            bbox_to_anchor=anchor,
            frameon=False,
            ncol=ncol,
            prop={
                "size": size * ts * (0.85 if long else 1.0),
                "weight": weight,
                "family": SANS,
            },
            handlelength=2.5 if key else 1.2,
            handletextpad=0.8 if key else 0.3,
            borderpad=0,
            columnspacing=1.2,
            labelspacing=0.55 if key else 0.5,
        )


def plot_reaction_map(
    paths_dir: Path,
    out_path: Path,
    band: str,
    others: list[str],
    title: str,
    reference: tuple[str, str, str] | None = None,
) -> None:
    """RMSD map, energy relief and structures of one converged band.

    The plate is ``chemparseplot.plot.neb_map.plot_neb_map`` (MethodsX 2026,
    doi:10.1016/j.mex.2026.103851). ``band`` is the path that is drawn; the
    images of the ``others`` add energies and projected gradients to the
    gradient-informed Matern fit. ``reference`` names a label, a band whose
    highest interior image is marked on the map and shown beside the path,
    and the line printed under that structure where the path structures carry
    an energy. A band that ends on a different saddle belongs in ``reference``
    and not in ``others``: its images project close to the drawn path at other
    energies.
    """
    band_path = paths_dir / band
    if not band_path.exists():
        return
    final = _read_con(band_path)
    r_pos = final[0]["positions"].reshape(-1)
    p_pos = final[-1]["positions"].reshape(-1)
    root_n = np.sqrt(len(final[0]["atoms"]))

    def distances(pos: np.ndarray) -> tuple[float, float]:
        return (
            float(np.linalg.norm(pos - r_pos) / root_n),
            float(np.linalg.norm(pos - p_pos) / root_n),
        )

    def key(frame: dict) -> tuple[int, int]:
        rr, rp = distances(frame["positions"].reshape(-1))
        return (int(round(rr * 500)), int(round(rp * 500)))

    rows = [(frame, 1) for frame in final]
    seen = {key(frame) for frame in final}
    for name in others:
        path = paths_dir / name
        if not path.exists():
            continue
        for frame in _read_con(path):
            k = key(frame)
            if k in seen:
                continue
            seen.add(k)
            rows.append((frame, 0))

    pos = np.asarray([frame["positions"].reshape(-1) for frame, _ in rows], dtype=float)
    grad = np.asarray([-frame["forces"].reshape(-1) for frame, _ in rows], dtype=float)
    energy = np.asarray([frame["energy"] for frame, _ in rows], dtype=float)
    steps = np.asarray([step for _, step in rows])
    rr = np.linalg.norm(pos - r_pos, axis=1) / root_n
    rp = np.linalg.norm(pos - p_pos, axis=1) / root_n
    grad_r, grad_p = rmsd_gradients(pos, grad, r_pos, p_pos)

    references = ()
    if reference is not None and (paths_dir / reference[1]).exists():
        ref_frames = _read_con(paths_dir / reference[1])
        ref_e = np.asarray([frame["energy"] for frame in ref_frames], dtype=float)
        top = 1 + int(np.argmax(ref_e[1:-1]))
        ref_r, ref_p = distances(ref_frames[top]["positions"].reshape(-1))
        # The name heads the structure card; its energy goes on the line
        # below, where the path structures carry theirs.
        ref_note = f"{ref_e[top] - ref_e[0]:.2f} eV, {reference[2]}"
        references = (
            MapReference(reference[0], ref_r, ref_p, ref_frames[top]["atoms"]),
        )

    data = fit_neb_map(
        rr,
        rp,
        energy,
        steps=steps,
        grad_r=grad_r,
        grad_p=grad_p,
        references=references,
        method="grad_matern",
        support_radius=MAP_SUPPORT_RADIUS,
    )
    # The colour scale and the relief follow the energies of the drawn band:
    # the fitted field is cut off a margin beyond them, so an extrapolated
    # peak or a higher image of another band cannot stretch the scale.
    band_e = data.energy
    margin = MAP_ENERGY_MARGIN * float(np.ptp(band_e))
    data = replace(
        data,
        field=replace(
            data.field,
            values=np.clip(
                data.field.values, band_e.min() - margin, band_e.max() + margin
            ),
        ),
    )
    # The plate carries its own type sizes; the journal preset of this script
    # is set aside while it is drawn.
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        matplotlib.rcParams.update(
            {"font.family": "sans-serif", "font.sans-serif": [SANS, "DejaVu Sans"]}
        )
        fig = plot_neb_map(
            data, [frame["atoms"] for frame in final], title=title, show_height=True
        )
        # The plate names the highest interior image by its index in the band
        # and prints "Reference" under a comparison structure. The highest
        # image of a climbing-image band is the climbing image, and the
        # comparison structure is described by the caller.
        for artist in fig.findobj(Text):
            text = artist.get_text()
            if text.startswith("Highest image "):
                artist.set_text("Climbing image")
            elif references and text == "Reference":
                artist.set_text(ref_note)
        # The relief, the field and its contours go into the PDF as images;
        # the band, the markers and the text stay vector. This keeps each
        # plate a small file.
        for ax in fig.axes:
            if ax.name == "3d":
                ax.set_rasterized(True)
                continue
            for artist in (*ax.images, *ax.collections):
                artist.set_rasterized(True)
        _plate_to_column(fig, NAT_COMP_SCI.width("double"))
        # 130 dpi at the column width keeps each plate under 256 KiB.
        fig.savefig(out_path, dpi=130)
        plt.close(fig)


# =============================================================================
# Figure C: Gradient-informed Matern (s, d) Landscape
#           via chemparseplot.plot.neb.plot_landscape_surface + rmsd_gradients
#           + automatic Paton-style xyzrender plot_structure_strip
# =============================================================================
def plot_claisen_bonds(paths_dir: Path, out_path: Path) -> None:
    """Claisen bands in the plane of the breaking and the forming bond.

    The breaking C2-O5 and the forming C0-C4 distance are read from each image
    of the converged UMA-S-1.1 bands, with the image energy relative to the
    reactant. A concerted band shortens C0-C4 while C2-O5 opens; a band that
    opens C2-O5 with C0-C4 still long has left for the dissociated pair.
    """
    bands = [
        ("Cartesian", "uma_17_claisen_cartesian_cineb_idpp.con", CARTESIAN, "s"),
        ("SOAP", "uma_17_claisen_soap_lbfgs_idpp.con", SOAP, "o"),
        ("ACE", "uma_17_claisen_ace_lbfgs_idpp.con", ACE, "^"),
        ("Morse-pair", "uma_17_claisen_morse_pair_lbfgs_idpp.con", MORSE, "D"),
    ]
    fig, (ax1, ax2) = journal_figure(
        NAT_COMP_SCI, "double", nrows=1, ncols=2, height=cm(6.2)
    )
    for label, name, colour, marker in bands:
        frames = _read_con(paths_dir / name)
        pos = [fr["positions"] for fr in frames]
        co = np.array([np.linalg.norm(x[2] - x[5]) for x in pos])
        cc = np.array([np.linalg.norm(x[0] - x[4]) for x in pos])
        energy = np.array([fr["energy"] for fr in frames])
        energy = energy - energy[0]
        top = int(np.nanargmax(energy))
        style = {
            "color": colour,
            "lw": 1.3,
            "marker": marker,
            "ms": 3.2,
            "mfc": "white",
            "mew": 0.9,
            "ls": "--" if label == "Cartesian" else "-",
            "zorder": 2 if label == "Cartesian" else 3,
        }
        ax1.plot(co, cc, label=label, **style)
        ax1.plot(co[top], cc[top], ls="", marker=marker, ms=4.6, color=colour, zorder=4)
        ax2.plot(co, energy, label=label, **style)
        ax2.plot(
            co[top], energy[top], ls="", marker=marker, ms=4.6, color=colour, zorder=4
        )
    ax1.set_xlabel("breaking C2–O5 distance (Å)")
    ax1.set_ylabel("forming C0–C4 distance (Å)")
    ax1.set_title("Bond plane", loc="left", fontweight="bold")
    ax2.set_xlabel("breaking C2–O5 distance (Å)")
    ax2.set_ylabel("energy relative to reactant (eV)")
    ax2.set_title("Energy along the bands", loc="left", fontweight="bold")
    ax1.legend(frameon=False, fontsize=6.5, loc="best")
    label_panels([ax1, ax2], journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, out_path)


def plot_claisen_landscape(paths_dir: Path, csv_dir: Path, out_path: Path) -> None:
    """Orthogonal deviation map (doi:10.1016/j.mex.2026.103851) with a gradient-informed Matern field."""
    systems = [
        (
            "uma_17_claisen",
            "Claisen [3,3], UMA-S-1.1",
            [
                (
                    "soap",
                    "uma_17_claisen_soap_lbfgs_idpp.con",
                    TEAL,
                    "Riem. SOAP (1.342 eV)",
                ),
                (
                    "cart",
                    "uma_17_claisen_cartesian_cineb_idpp.con",
                    CORAL,
                    "Cart. CI-NEB (2.264 eV)",
                ),
                ("ace", "uma_17_claisen_ace_lbfgs_idpp.con", INDIGO, "Riem. ACE"),
            ],
            [
                "uma_17_claisen_morse_pair_lbfgs_idpp.con",
                "uma_17_claisen_riemannian_soap_metric_ocineb_idpp.con",
                "uma_17_claisen_cartesian_ocineb_idpp.con",
            ],
            "15x,20y,0z",
        ),
        (
            "uma_09_parentdielsalder",
            "Diels–Alder [4+2], UMA-S-1.1",
            [
                (
                    "soap",
                    "uma_09_parentdielsalder_soap_lbfgs_idpp.con",
                    TEAL,
                    "Riem. SOAP (0.871 eV)",
                ),
                (
                    "cart",
                    "uma_09_parentdielsalder_cartesian_cineb_idpp.con",
                    CORAL,
                    "Cart. CI-NEB",
                ),
            ],
            [
                "uma_09_parentdielsalder_ace_lbfgs_idpp.con",
                "uma_09_parentdielsalder_morse_pair_lbfgs_idpp.con",
                "uma_09_parentdielsalder_riemannian_soap_ocineb_idpp.con",
                "uma_09_parentdielsalder_cartesian_ocineb_idpp.con",
            ],
            "25x,-15y,0z",
        ),
    ]

    # Landscape over a strip of structures. The landscape keeps one length
    # scale on both axes, since s and d are both RMSD distances.
    box_aspect = 0.62
    # Separate subfigures, so the strips use the full column width instead of
    # inheriting the margins of the landscape axes and colorbars.
    fig = plt.figure(
        figsize=(NAT_COMP_SCI.width("double"), cm(9.8)), layout="constrained"
    )
    sub_top, sub_bot = fig.subfigures(2, 1, height_ratios=[1.5, 1.0])
    land_axes = sub_top.subplots(1, 2)
    strip_axes = sub_bot.subplots(1, 2)
    top_axes = []

    for col_i, (sys_key, title, band_specs, extra_cons, rot_str) in enumerate(systems):
        ax = land_axes[col_i]
        ax_strip = strip_axes[col_i]
        top_axes.append(ax)

        loaded = []
        for tag, fname, col, lbl in band_specs:
            p = paths_dir / fname
            if p.exists():
                loaded.append((tag, _read_con(p), col, lbl))
        if not loaded:
            continue

        ref_frames = loaded[0][1]
        r_pos = ref_frames[0]["positions"].reshape(-1)
        p_pos = ref_frames[-1]["positions"].reshape(-1)
        e0 = ref_frames[0]["energy"]
        root_n = np.sqrt(len(ref_frames[0]["atoms"]))

        # Collect all exact (positions, energies, forces) from every converged .con band for grad_matern GP!
        all_pos, all_grad, all_e = [], [], []
        seen_keys: set[tuple[int, int]] = set()
        all_con_sources = [frs for _, frs, _, _ in loaded]
        for ef in extra_cons:
            ep = paths_dir / ef
            if ep.exists():
                all_con_sources.append(_read_con(ep))

        for frs in all_con_sources:
            for fr in frs:
                pos = fr["positions"].reshape(-1)
                rr_i = float(np.linalg.norm(pos - r_pos) / root_n)
                rp_i = float(np.linalg.norm(pos - p_pos) / root_n)
                key = (int(round(rr_i * 500)), int(round(rp_i * 500)))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                all_pos.append(pos)
                all_grad.append(-fr["forces"].reshape(-1))
                all_e.append(float(fr["energy"] - e0))

        pos_arr = np.asarray(all_pos, dtype=float)
        grad_arr = np.asarray(all_grad, dtype=float)
        e_arr = np.asarray(all_e, dtype=float)
        rr_arr = np.linalg.norm(pos_arr - r_pos, axis=1) / root_n
        rp_arr = np.linalg.norm(pos_arr - p_pos, axis=1) / root_n

        # Exact projected RMSD gradients via chemparseplot.plot.surrogate.rmsd_gradients
        gr_arr, gp_arr = rmsd_gradients(pos_arr, grad_arr, r_pos, p_pos)
        basis = compute_projection_basis(rr_arr, rp_arr)

        s_fit, d_fit = project_to_sd(rr_arr, rp_arr, basis)
        s_span = max(0.3, float(np.ptp(s_fit)))
        xlim = (float(s_fit.min()) - 0.08 * s_span, float(s_fit.max()) + 0.08 * s_span)
        d_mid = 0.5 * float(d_fit.min() + d_fit.max())
        d_half = 0.5 * box_aspect * (xlim[1] - xlim[0])
        ylim = (d_mid - d_half, d_mid + d_half)
        plot_landscape_surface(
            ax,
            rr_arr,
            rp_arr,
            gr_arr,
            gp_arr,
            e_arr,
            method="grad_matern",
            cmap="ruhi_diverging",
            show_pts=False,
            project_path=True,
            basis=basis,
            xlim=xlim,
            ylim=ylim,
            auto_thin=True,
            max_surface_points=48,
            show_variance_contours=False,
            # Fade cells farther from every observation than 11% of the
            # progress span: the surface there is the prior, not data.
            fade_distance_above=0.11 * float(np.ptp(s_fit)),
        )
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")

        # Overlay final converged bands in the shared (s, d) reaction-valley frame
        soap_pk_idx = 0
        cart_pk_idx = 0
        for tag, frs, col, lbl in loaded:
            bpos = np.array([f["positions"].reshape(-1) for f in frs])
            be = np.array([f["energy"] - e0 for f in frs])
            brr = np.linalg.norm(bpos - r_pos, axis=1) / root_n
            brp = np.linalg.norm(bpos - p_pos, axis=1) / root_n
            s_b, d_b = project_to_sd(brr, brp, basis)
            ls = "--" if tag == "cart" else ("-." if "oci" in tag else "-")
            lw = 2.0 if tag in ("soap", "soap_oci") else 1.45
            ax.plot(
                s_b,
                d_b,
                color=col,
                linestyle=ls,
                linewidth=lw,
                marker="o",
                markersize=3.6,
                markeredgecolor="white",
                markeredgewidth=0.45,
                label=lbl,
                zorder=6 if tag == "soap" else 5,
            )
            pk = int(np.argmax(be))
            if tag == "soap":
                soap_pk_idx = pk
                ax.scatter(
                    [s_b[pk]],
                    [d_b[pk]],
                    marker="*",
                    s=95,
                    c=RUHI_COLORS["sunshine"],
                    edgecolors="black",
                    linewidths=0.7,
                    zorder=9,
                )
            elif tag == "cart":
                cart_pk_idx = pk
                if sys_key == "uma_17_claisen":
                    ax.scatter(
                        [s_b[pk]],
                        [d_b[pk]],
                        marker="D",
                        s=46,
                        facecolors="white",
                        edgecolors=CORAL,
                        linewidths=1.4,
                        zorder=8,
                    )

        # Colorbar as tall as the equal-aspect panel, not as the grid cell.
        cb = landscape_colorbar(ax, r"$\Delta E$ (eV)")
        field = cb.mappable
        cb.remove()
        cb = fig.colorbar(field, cax=ax.inset_axes([1.03, 0.0, 0.035, 1.0]))
        cb.ax.tick_params(labelsize=6.0)
        cb.set_label(r"$\Delta E$ (eV)", fontsize=6.6)
        ax.set_title(title, fontsize=7.0, pad=4, loc="center")
        ax.set_xlabel(r"Reaction progress $s$ ($\mathrm{\AA}$ RMSD)", fontsize=6.6)
        ax.set_ylabel(r"Valley deviation $d$ ($\mathrm{\AA}$ RMSD)", fontsize=6.6)
        ax.tick_params(labelsize=6.0)
        leg = ax.legend(
            frameon=True,
            framealpha=0.85,
            edgecolor="none",
            fontsize=5.6,
            loc="lower left",
            handlelength=2.0,
            borderaxespad=0.4,
        )
        leg.set_zorder(20)

        # Automatic Paton-style xyzrender structure strip directly beneath each 2D landscape
        soap_frs = loaded[0][1]
        cart_frs = loaded[1][1]
        if sys_key == "uma_17_claisen":
            strip_atoms = [
                soap_frs[0]["atoms"],
                soap_frs[soap_pk_idx]["atoms"],
                cart_frs[cart_pk_idx]["atoms"],
                soap_frs[-1]["atoms"],
            ]
            strip_labels = [
                "Reactant\n0.00 eV",
                f"SOAP TS\n+{soap_frs[soap_pk_idx]['energy'] - e0:.2f} eV",
                f"Cart. saddle\n+{cart_frs[cart_pk_idx]['energy'] - cart_frs[0]['energy']:.2f} eV",
                f"Product\n{soap_frs[-1]['energy'] - e0:+.2f} eV".replace(
                    "-", "\u2212"
                ),
            ]
            strip_colors = [None, TEAL, CORAL, None]
        else:
            pre_idx = max(1, soap_pk_idx - 1)
            strip_atoms = [
                soap_frs[0]["atoms"],
                soap_frs[pre_idx]["atoms"],
                soap_frs[soap_pk_idx]["atoms"],
                soap_frs[-1]["atoms"],
            ]
            strip_labels = [
                "Reactants\n0.00 eV",
                f"Before TS\n+{soap_frs[pre_idx]['energy'] - e0:.2f} eV",
                f"SOAP TS\n+{soap_frs[soap_pk_idx]['energy'] - e0:.2f} eV",
                f"Product\n{soap_frs[-1]['energy'] - e0:+.2f} eV".replace(
                    "-", "\u2212"
                ),
            ]
            strip_colors = [None, None, TEAL, None]
        plot_structure_strip(
            ax_strip,
            strip_atoms,
            labels=strip_labels,
            xyzrender_config="paton",
            # One face-on view and one length scale for the four structures,
            # so a longer bond reads as longer.
            rotation="principal",
            uniform_scale=True,
            width_fill_fraction=0.9,
            show_dividers=True,
            divider_color="#B8C2C8",
            divider_style=":",
            label_fontsize=6.2,
            label_colors=strip_colors,
            sublabel_weight="normal",
        )

    # label_panels resolves positions on a Figure; these axes live in a
    # SubFigure, so the letters are placed directly.
    for letter, ax in zip("ab", top_axes, strict=True):
        ax.text(
            -0.2,
            1.08,
            letter,
            transform=ax.transAxes,
            fontsize=NAT_COMP_SCI.class_sizes[0],
            fontweight="bold",
            ha="left",
            va="bottom",
        )
    save_figure(fig, out_path)
    plt.close(fig)


# =============================================================================
# Figure D: 100% Vector MLIP Bonding Atlas (UMA Claisen Spurious vs True TS + Diels-Alder)
# =============================================================================
def plot_mlip_bonding_atlas(paths_dir: Path, out_path: Path) -> None:
    """100% vector molecular bonding atlas exposing the UMA Claisen spurious vs concerted TS."""
    # The Cartesian Claisen band meets its force tolerance on a dissociated
    # pair, which is not the concerted transition structure: its column is
    # named after what it is, the highest image of that band.
    specs = [
        (
            "UMA-S-1.1 Claisen rearrangement",
            paths_dir / "uma_17_claisen_soap_lbfgs_idpp.con",
            paths_dir / "uma_17_claisen_cartesian_cineb_idpp.con",
            "Riemannian SOAP TS",
            "Cartesian band, highest image",
        ),
        (
            "UMA-S-1.1 parent Diels–Alder cycloaddition",
            paths_dir / "uma_09_parentdielsalder_soap_lbfgs_idpp.con",
            paths_dir / "uma_09_parentdielsalder_cartesian_cineb_idpp.con",
            "Riemannian SOAP TS",
            "Cartesian CI-NEB TS",
        ),
        (
            "UMA-S-1.1 vinyl alcohol tautomerization",
            paths_dir / "uma_14_vinyl_alcohol_soap_lbfgs_idpp.con",
            paths_dir / "uma_14_vinyl_alcohol_cartesian_cineb_idpp.con",
            "Riemannian SOAP TS",
            "Cartesian CI-NEB TS",
        ),
    ]
    specs = [spec for spec in specs if spec[1].exists() and spec[2].exists()]

    cases = []
    for title, soap_con, cart_con, soap_lbl, cart_lbl in specs:
        s_frs = _read_con(soap_con)
        c_frs = _read_con(cart_con)
        e_s = np.array([f["energy"] for f in s_frs])
        e_c = np.array([f["energy"] for f in c_frs])
        ts_s = int(np.argmax(e_s))
        ts_c = int(np.argmax(e_c))
        e0 = e_s[0]

        raw_states = [
            ("Reactant", s_frs[0]["atoms"], 0.0),
            (soap_lbl, s_frs[ts_s]["atoms"], float(e_s[ts_s] - e0)),
            ("Product", s_frs[-1]["atoms"], float(e_s[-1] - e0)),
            (cart_lbl, c_frs[ts_c]["atoms"], float(e_c[ts_c] - e_c[0])),
        ]
        aligned = align_reaction(
            [s[1] for s in raw_states], reference=1, weights="mass"
        )
        pairs = changed_bonds(aligned[0], aligned[2], limit=2)

        states = []
        for (st_title, _, de_ev), frame in zip(raw_states, aligned, strict=True):
            bo = _pauling_bond_orders(frame)
            labels, bonds = zero_based_bonds(frame, pairs, bo)
            states.append(
                {
                    "title": st_title,
                    "labels": labels,
                    "subtitle": f"\u0394E = {de_ev:+.3f} eV"
                    if de_ev != 0.0
                    else "\u0394E = 0.000 eV",
                    "symbols": frame.get_chemical_symbols(),
                    "positions": frame.positions.copy(),
                    "bond_orders": bo,
                    "bonds": bonds,
                }
            )
        cases.append({"title": f"{title} ({len(aligned[0])} atoms)", "states": states})

    fig = plot_bonding_atlas(
        cases,
        width=NAT_COMP_SCI.width("double"),
        cmap="ruhi_bond_order",
        vmax=2.5,
        title_size=8.2,
        header_size=7.3,
        note_size=6.3,
        highlight_column=3,
        highlight_color=CORAL,
    )
    # Replace default "Wiberg bond order" colorbar label honestly with "Pauling bond order".
    for ax_c in fig.axes:
        if "Wiberg" in ax_c.get_xlabel():
            ax_c.set_xlabel(ax_c.get_xlabel().replace("Wiberg", "Pauling"))
        if "Wiberg" in ax_c.get_ylabel():
            ax_c.set_ylabel(ax_c.get_ylabel().replace("Wiberg", "Pauling"))
        for txt in ax_c.texts:
            if "Wiberg" in txt.get_text():
                txt.set_text(txt.get_text().replace("Wiberg", "Pauling"))
    for txt in fig.texts:
        if "Wiberg" in txt.get_text():
            txt.set_text(txt.get_text().replace("Wiberg", "Pauling"))
    tidy_atlas(fig, cases)
    save_figure(fig, out_path)
    plt.close(fig)


# =============================================================================
# Figure E: 4-Tier Cost Ladder (CI-NEB -> Riem CI-NEB -> OCI-NEB -> GPRidge) + Sparse SOAP
# =============================================================================
def plot_ocineb_gpridge_ladder(
    mlip: pd.DataFrame,
    ocineb: pd.DataFrame | None,
    gpridge: pd.DataFrame,
    gpr_sparse: pd.DataFrame,
    out_path: Path,
) -> None:
    """Unified ecosystem figure: 4-tier Baker UMA cost ladder + sparse SOAP active-region scaling."""
    focal = [
        ("01_hcn", "01 HCN (3 at.)"),
        ("03_h2co", r"03 $\mathrm{H_2CO}$ (4 at.)"),
        ("19_hnccs", "19 HNCCS (5 at.)"),
        ("14_vinyl_alcohol", "14 Vinyl alc. (7 at.)"),
        ("17_claisen", "17 Claisen (14 at.)"),
        ("09_parentdielsalder", "09 Diels–Alder (16 at.)"),
    ]

    fig, (ax_l, ax_r) = journal_figure(
        NAT_COMP_SCI, "double", nrows=1, ncols=2, height=cm(8.0)
    )

    y_base = np.arange(len(focal))[::-1].astype(float)
    for idx, (lbl, pretty) in enumerate(focal):
        yi = y_base[idx]
        if idx % 2 == 1:
            ax_l.axhspan(yi - 0.45, yi + 0.45, color="#F3F5F4", zorder=0)

        sys_name = f"uma_{lbl}"
        c_row = mlip[
            (mlip["system"] == sys_name) & (mlip["method"] == "cartesian_cineb")
        ]
        s_row = mlip[
            (mlip["system"] == sys_name)
            & (mlip["method"] == "descriptor_cineb")
            & (mlip["descriptor"] == "soap")
        ]
        g_row = gpridge[gpridge["label"] == lbl]

        pts_x = []
        all_row_x = []
        if not g_row.empty:
            gc = float(g_row.iloc[0]["search_calls_median"])
            pts_x.append(gc)
            all_row_x.append(gc)
            ax_l.scatter(
                [gc],
                [yi - 0.16],
                color=STEEL,
                marker="s",
                s=34,
                edgecolor="white",
                linewidth=0.45,
                zorder=5,
            )
        if ocineb is not None and not ocineb.empty:
            co_row = ocineb[
                (ocineb["system"] == sys_name)
                & (ocineb["method"] == "cartesian_ocineb")
            ]
            ro_row = ocineb[
                (ocineb["system"] == sys_name)
                & (ocineb["method"] == "riemannian_soap_ocineb")
            ]
            if not co_row.empty:
                coc = float(co_row.iloc[0]["force_calls"])
                all_row_x.append(coc)
                ok = bool(co_row.iloc[0]["converged"]) and not (
                    lbl == "17_claisen" and float(co_row.iloc[0]["barrier"]) > 1.8
                )
                if ok:
                    pts_x.append(coc)
                    ax_l.scatter(
                        [coc],
                        [yi + 0.04],
                        color="#6A4C93",
                        marker="^",
                        s=32,
                        edgecolor="white",
                        linewidth=0.4,
                        zorder=4,
                    )
                else:
                    ax_l.scatter(
                        [coc],
                        [yi + 0.04],
                        color=CORAL,
                        marker="x",
                        s=32,
                        linewidth=1.2,
                        zorder=5,
                    )
            if not ro_row.empty:
                roc = float(ro_row.iloc[0]["force_calls"])
                all_row_x.append(roc)
                ok = bool(ro_row.iloc[0]["converged"]) and not (
                    lbl == "17_claisen" and float(ro_row.iloc[0]["barrier"]) > 1.8
                )
                if ok:
                    pts_x.append(roc)
                    ax_l.scatter(
                        [roc],
                        [yi - 0.04],
                        color=COPPER,
                        marker="v",
                        s=32,
                        edgecolor="white",
                        linewidth=0.4,
                        zorder=4,
                    )
                else:
                    ax_l.scatter(
                        [roc],
                        [yi - 0.04],
                        facecolors="white",
                        edgecolors=COPPER,
                        marker="D",
                        s=26,
                        linewidth=1.1,
                        zorder=5,
                    )
        if not s_row.empty:
            sc = float(s_row.iloc[0]["force_calls"])
            pts_x.append(sc)
            all_row_x.append(sc)
            ax_l.scatter(
                [sc],
                [yi + 0.14],
                color=TEAL,
                marker="o",
                s=32,
                edgecolor="white",
                linewidth=0.45,
                zorder=4,
            )
        if not c_row.empty:
            cc = float(c_row.iloc[0]["force_calls"])
            all_row_x.append(cc)
            is_spur = lbl == "17_claisen"
            if is_spur:
                ax_l.scatter(
                    [cc],
                    [yi + 0.22],
                    facecolors="white",
                    edgecolors=CORAL,
                    marker="D",
                    s=30,
                    linewidth=1.1,
                    zorder=5,
                )
            else:
                pts_x.append(cc)
                ax_l.scatter(
                    [cc],
                    [yi + 0.22],
                    color=SLATE,
                    marker="o",
                    s=28,
                    edgecolor="white",
                    linewidth=0.4,
                    zorder=3,
                )

        if len(pts_x) >= 2:
            ax_l.plot(
                [min(pts_x), max(pts_x)],
                [yi, yi],
                color="#C7D0CC",
                linewidth=1.1,
                zorder=1,
            )
            ratio = max(pts_x) / min(pts_x)
            ax_l.text(
                max(all_row_x) * 1.18,
                yi,
                f"{ratio:.1f}×",
                va="center",
                ha="left",
                fontsize=6.0,
                color=STEEL,
                fontweight="bold",
            )

    ax_l.set_xscale("log")
    ax_l.set_xlim(18.0, 5600.0)
    _plain_log_ticks(ax_l.xaxis, 18.0, 5600.0)
    ax_l.set_yticks(y_base)
    ax_l.set_yticklabels([p for _, p in focal])
    ax_l.set_ylim(-0.6, len(focal) - 0.4)
    ax_l.set_xlabel("UMA-S-1.1 oracle force evaluations (log scale)")
    ax_l.set_title("Four-tier Baker-6 oracle evaluation ladder")
    ax_l.grid(axis="x", alpha=0.22, linewidth=0.4)

    # Panel b: gpr_optim SparseAtomEnvironments SOAP active-region Jacobian entries vs full dense
    full_dense = gpr_sparse[gpr_sparse["active_frac"] == 1.0].sort_values("n_atoms")
    if not full_dense.empty:
        ax_r.loglog(
            full_dense["n_atoms"],
            full_dense["dense_entries"] / 1e3,
            color=SLATE,
            linestyle="--",
            linewidth=1.3,
            label="full dense",
            zorder=2,
        )
    for idx, (frac, grp) in enumerate(
        sorted(gpr_sparse.groupby("active_frac"), reverse=True)
    ):
        grp = grp.sort_values("n_atoms")
        st = series_style(idx)
        lbl = f"active {int(round(frac * 100))}%"
        ax_r.loglog(grp["n_atoms"], grp["sparse_entries"] / 1e3, label=lbl, **st)

    ax_r.set_xlabel("Total slab atoms $N$ (log scale)")
    ax_r.set_ylabel(r"Stored SOAP Jacobian entries ($\times 10^3$)")
    ax_r.set_title("gpr_optim active-region SOAP (rgdesc-core)")
    ax_r.set_xlim(14, 340)
    _plain_log_ticks(ax_r.xaxis, 14, 340)
    ax_r.grid(True, alpha=0.22, linewidth=0.4)
    direct_labels(ax_r, side="right")

    handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            color=STEEL,
            markersize=5.0,
            label="GPRidge v1.1.1 (surrogate)",
        ),
        Line2D(
            [0],
            [0],
            marker="v",
            linestyle="none",
            color=COPPER,
            markersize=5.2,
            label="Riem. SOAP + OCI-NEB",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            linestyle="none",
            color="#6A4C93",
            markersize=5.2,
            label="Cartesian OCI-NEB",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color=TEAL,
            markersize=5.0,
            label="Riem. SOAP CI-NEB",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color=SLATE,
            markersize=4.8,
            label="Cartesian CI-NEB",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor=CORAL,
            markersize=4.8,
            label="Spurious flat TS",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=6.3,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    label_panels([ax_l, ax_r], journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, out_path)
    plt.close(fig)


def plot_rgmin_relax(rgmin_df: pd.DataFrame, out_path: Path) -> None:
    """Dolan-More profile of the rgmin solvers on UMA & PET-MAD; per-system effects are in fig_stats_rgmin."""
    solvers_meta = [
        ("lbfgs_soap_precon", "L-BFGS + SOAP precon", TEAL, "-", 2.1, "o"),
        ("lbfgs_morse_precon", "L-BFGS + Morse-pair precon", AMBER, "-", 1.75, "s"),
        ("rlbfgs_soap_manifold", "RLBFGS (SOAP Manifold)", COPPER, "-.", 1.95, "^"),
        ("rlbfgs_morse_manifold", "RLBFGS (Morse Manifold)", CORAL, "-.", 1.95, "P"),
        ("lbfgs_lindh", "L-BFGS + Lindh Hessian", INDIGO, ":", 1.65, "D"),
        ("rlbfgs_rigid", "RLBFGS (RigidQuotient)", "#6A4C93", "-.", 1.55, "v"),
        ("lbfgs_euclidean", "L-BFGS (Euclidean)", SLATE, "--", 1.65, "X"),
    ]

    # Build Dolan-More rows across all 12 (backend, system) instances
    rows: list[dict] = []
    for r in rgmin_df.itertuples():
        rows.append(
            {
                "set": "all",
                "label": f"{r.backend}_{r.system}",
                "method": str(r.solver),
                "accepted": bool(r.converged),
                "search_calls": float(r.evals),
            }
        )

    present = [m for m, *_ in solvers_meta if any(r["method"] == m for r in rows)]
    rep = performance_ratios(rows, "all", present, "search_calls")
    finite = [v for vals in rep["ratios"].values() for v in vals if v is not None]
    upper = max(3.5, max(finite, default=2.0) * 1.15)
    xs = np.array(sorted({1.0, upper, *finite}))

    fig, ax_l = journal_figure(NAT_COMP_SCI, "single", nrows=1, ncols=1, height=cm(7.8))

    legend_handles = {}
    for mkey, mlabel, mcol, mls, mlw, mmark in solvers_meta:
        if mkey not in present:
            continue
        vals = np.array([np.inf if v is None else v for v in rep["ratios"][mkey]])
        frac = (vals[:, None] <= xs).mean(axis=0)
        (ln,) = ax_l.step(
            xs,
            frac,
            where="post",
            color=mcol,
            linestyle=mls,
            linewidth=mlw,
            label=mlabel,
            zorder=4 if "soap" in mkey or "morse" in mkey else 2,
        )
        legend_handles[mkey] = ln

    ax_l.set_xscale("log", base=2)
    ax_l.set_xlim(1.0, upper)
    ax_l.set_ylim(-0.03, 1.06)
    ax_l.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_l.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}×"))
    ax_l.set_xlabel(r"Cost factor $\tau$ relative to best solver")
    ax_l.set_ylabel("Converged fraction (12 MLIP systems)")
    ax_l.set_title("Local minimization: Dolan–Moré profile (rgmin)")
    ax_l.grid(True, alpha=0.22, linewidth=0.4)

    fig.legend(
        handles=[legend_handles[m] for m in present],
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=6.3,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    save_figure(fig, out_path)
    plt.close(fig)


def plot_tangent_ablation(ab_df: pd.DataFrame, out_path: Path) -> None:
    """Dolan-More profile of the SOAP tangent and spring variants; per-variant effects are in fig_stats_tangent."""
    variants_meta = [
        ("improved_ew_high", "Improved + EW (High)", TEAL, "-", 2.1, "o"),
        ("spline_ew_high", "Spline + EW (High)", COPPER, "-.", 1.9, "^"),
        ("simple_ew_high", "Simple + EW (High)", SLATE, "--", 1.6, "v"),
        ("improved_ew_low", "Improved + EW (Low)", INDIGO, "-", 1.7, "s"),
        ("improved_uniform", "Improved + Uniform k", AMBER, ":", 1.75, "D"),
        ("improved_dneb", "Improved + DNEB", "#6A4C93", "-.", 1.65, "P"),
    ]

    def _is_ok(r) -> bool:
        if not bool(r.converged):
            return False
        if "17_claisen" in str(r.system) and float(r.barrier_eV) > 1.80:
            return False
        return True

    rows = [
        {
            "set": "all",
            "label": str(r.system),
            "method": str(r.variant),
            "accepted": _is_ok(r),
            "search_calls": float(r.force_calls),
        }
        for r in ab_df.itertuples()
    ]
    present = [m for m, *_ in variants_meta if any(r["method"] == m for r in rows)]
    rep = performance_ratios(rows, "all", present, "search_calls")
    finite = [v for vals in rep["ratios"].values() for v in vals if v is not None]
    upper = max(3.5, max(finite, default=2.0) * 1.15)
    xs = np.array(sorted({1.0, upper, *finite}))

    fig, ax_l = journal_figure(NAT_COMP_SCI, "single", nrows=1, ncols=1, height=cm(8.0))

    legend_handles = {}
    for mkey, mlabel, mcol, mls, mlw, _mm in variants_meta:
        if mkey not in present:
            continue
        vals = np.array([np.inf if v is None else v for v in rep["ratios"][mkey]])
        frac = (vals[:, None] <= xs).mean(axis=0)
        (ln,) = ax_l.step(
            xs,
            frac,
            where="post",
            color=mcol,
            linestyle=mls,
            linewidth=mlw,
            label=mlabel,
            zorder=4 if mkey in ("improved_ew_high", "spline_ew_high") else 2,
        )
        legend_handles[mkey] = ln

    ax_l.set_xscale("log", base=2)
    ax_l.set_xlim(1.0, upper)
    ax_l.set_ylim(-0.03, 1.06)
    ax_l.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_l.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}×"))
    ax_l.set_xlabel(r"Cost factor $\tau$ relative to best variant")
    ax_l.set_ylabel("Certified TS fraction (8 MLIP reactions)")
    ax_l.set_title("SOAP tangent/spring modularity: Dolan–Moré")
    ax_l.grid(True, alpha=0.22, linewidth=0.4)

    fig.legend(
        handles=[legend_handles[m] for m in present],
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=6.3,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    save_figure(fig, out_path)
    plt.close(fig)


def plot_multisaddle_akmc(
    syl_df: pd.DataFrame | None,
    ms_df: pd.DataFrame | None,
    out_path: Path,
    seeds_df: pd.DataFrame | None = None,
) -> None:
    """Two-panel figure: Sylvester Morse-index & Hessian conditioning + LJ7 multi-saddle aKMC discovery.

    Panel b follows one seed. The single-seed table holds the Euclidean
    policies; the metric dimer policies are in the table of paired seeds, so
    the rows of the same seed are taken from there when it is given. Names and
    colours are those of the operations figure (figstyle.py).
    """
    fig, (ax_l, ax_r) = journal_figure(
        NAT_COMP_SCI, "double", nrows=1, ncols=2, height=cm(7.8)
    )

    # Panel a: Sylvester Morse-index preservation & positive-subspace Hessian condition number drop
    if syl_df is not None and not syl_df.empty:
        pretty_syl = {
            "uma_03_h2co": r"$\mathrm{H_2CO}$ (4 at.)",
            "uma_14_vinyl_alcohol": "Vinyl alc. (7 at.)",
            "uma_09_parentdielsalder": "Diels–Alder (16 at.)",
            "uma_17_claisen": "Claisen (14 at.)",
        }
        y = np.arange(len(syl_df))[::-1].astype(float)
        h = 0.32
        ax_l.barh(
            y + h / 2,
            syl_df["kappa_pos_eucl"],
            height=h,
            color=CARTESIAN,
            alpha=0.85,
            label=r"Euclidean $H_Z$",
        )
        ax_l.barh(
            y - h / 2,
            syl_df["kappa_pos_riem"],
            height=h,
            color=SOAP,
            alpha=0.95,
            label=r"Riemannian $G_\lambda^{-1/2} H_Z G_\lambda^{-1/2}$",
        )
        for yi, r in zip(y, syl_df.itertuples(), strict=True):
            xmax = max(float(r.kappa_pos_eucl), float(r.kappa_pos_riem))
            tag = f"{r.cond_ratio:.1f}× | idx {int(r.n_neg_eucl)}={int(r.n_neg_riem)}"
            ax_l.text(
                xmax * 1.15,
                yi,
                tag,
                va="center",
                ha="left",
                fontsize=5.8,
                color=STEEL,
                fontweight="bold",
            )
        ax_l.set_xscale("log")
        xmax_all = max(
            float(syl_df["kappa_pos_eucl"].max()), float(syl_df["kappa_pos_riem"].max())
        )
        ax_l.set_xlim(1.0, xmax_all * 12.0)
        _plain_log_ticks(ax_l.xaxis, 1.0, xmax_all * 12.0)
        ax_l.set_yticks(y)
        ax_l.set_yticklabels([pretty_syl.get(s, s) for s in syl_df["system"]])
        ax_l.set_ylim(-0.55, len(y) - 0.15)
        ax_l.set_xlabel(r"Positive-subspace Hessian condition number $\kappa_+$ (log)")
        ax_l.set_title("Index preservation and conditioning (UMA)")
        ax_l.legend(
            frameon=False,
            loc="upper right",
            bbox_to_anchor=(1.0, 1.01),
            ncol=2,
            fontsize=5.2,
            columnspacing=0.8,
            handlelength=1.4,
        )
        ax_l.grid(axis="x", alpha=0.22, linewidth=0.4)

    # Panel b: Multi-saddle basin escape discovery curve on LJ7 (D5h -> competing exit saddles)
    if ms_df is not None and not ms_df.empty:
        if seeds_df is not None and not seeds_df.empty:
            # The seed of the single-seed table: the one whose random
            # Cartesian launches spend the same force calls.
            ref = ms_df[ms_df["policy"] == "cartesian_random"].sort_values("launch_idx")
            seed = seeds_df["seed"].iloc[0]
            for cand, grp in seeds_df[seeds_df["policy"] == "cartesian_random"].groupby(
                "seed"
            ):
                calls = grp.sort_values("launch_idx")["cum_force_calls"].to_numpy()
                if np.array_equal(calls, ref["cum_force_calls"].to_numpy()):
                    seed = cand
                    break
            ms_df = seeds_df[seeds_df["seed"] == seed]
        pol_meta = [
            *MULTISADDLE_POLICIES,
            (
                "cartesian_deflated",
                "Cartesian, random + deflation",
                CARTESIAN,
                ":",
                False,
            ),
        ]
        for pkey, plbl, pcol, pls, main in pol_meta:
            sub = ms_df[ms_df["policy"] == pkey].sort_values("launch_idx")
            if sub.empty:
                continue
            cx = [0.0] + (sub["cum_force_calls"].astype(float) / 1000.0).tolist()
            cy = [0.0] + sub["cum_unique_mechanisms"].astype(float).tolist()
            ax_r.step(
                cx,
                cy,
                where="post",
                color=pcol,
                linestyle=pls,
                linewidth=1.7 if main else 1.0,
                label=plbl,
                zorder=3 if main else 2,
            )
        ax_r.set_xlabel(r"Cumulative Lanczos force evaluations ($\times 10^3$)")
        ax_r.set_ylabel("unique index-1 saddles found")
        ax_r.set_title(r"$\mathrm{LJ}_7\ D_{5h}$ multi-saddle search, one seed")
        ax_r.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.2),
            ncol=2,
            fontsize=5.6,
            handlelength=2.2,
            columnspacing=0.8,
        )
        ax_r.grid(True, alpha=0.22, linewidth=0.4)

    label_panels([ax_l, ax_r], journal=NAT_COMP_SCI, fontweight="bold")
    save_figure(fig, out_path)
    plt.close(fig)


def append_ocineb_gpridge_macros(
    ocineb: pd.DataFrame | None,
    gpridge: pd.DataFrame | None,
    rgmin_df: pd.DataFrame | None,
    ab_df: pd.DataFrame | None,
    syl_df: pd.DataFrame | None,
    ms_df: pd.DataFrame | None,
    macros_path: Path,
    gpr_desc_df: pd.DataFrame | None = None,
    paths_dir: Path | None = None,
) -> None:
    """Append OCI-NEB and GPRidge v1.1.1 macros cleanly into results/macros.tex."""
    existing = macros_path.read_text() if macros_path.exists() else ""
    marker = "% --- OCI-NEB & GPRidge macros ---"
    if marker in existing:
        existing = existing[: existing.index(marker)].rstrip() + "\n"

    extra = [marker]
    if gpridge is not None and not gpridge.empty:
        foc = gpridge[gpridge["in_focal6"] == True]  # noqa: E712
        extra.append(
            f"\\newcommand{{\\GpridgeBakerAllCert}}{{{int(gpridge['all_certified'].sum())}}}"
        )
        extra.append(f"\\newcommand{{\\GpridgeBakerTotal}}{{{len(gpridge)}}}")
        extra.append(
            f"\\newcommand{{\\GpridgeFocalMinCalls}}{{{int(foc['search_calls_median'].min())}}}"
        )
        extra.append(
            f"\\newcommand{{\\GpridgeFocalMaxCalls}}{{{int(foc['search_calls_median'].max())}}}"
        )
        for lbl, macro in [
            ("01_hcn", "GpridgeHcnCalls"),
            ("03_h2co", "GpridgeHtwoCoCalls"),
            ("14_vinyl_alcohol", "GpridgeVinylCalls"),
            ("19_hnccs", "GpridgeHnccsCalls"),
            ("09_parentdielsalder", "GpridgeDaCalls"),
            ("17_claisen", "GpridgeClaisenCalls"),
        ]:
            hit = gpridge[gpridge["label"] == lbl]
            if not hit.empty:
                extra.append(
                    f"\\newcommand{{\\{macro}}}{{{int(hit.iloc[0]['search_calls_median'])}}}"
                )

    if ocineb is not None and not ocineb.empty:
        extra.append(f"\\newcommand{{\\OcinebTotalRuns}}{{{len(ocineb)}}}")
        # Per-arm and per-potential counts (OcinebUmaCartConv, ...) are written
        # by scripts/derived_macros.py, which covers every arm of the table.

        def _oc(sys_name: str, method: str, col: str) -> float | None:
            sub = ocineb[(ocineb["system"] == sys_name) & (ocineb["method"] == method)]
            return float(sub.iloc[0][col]) if not sub.empty else None

        oc_map = [
            (
                "UmaDaCartOcinebCalls",
                "uma_09_parentdielsalder",
                "cartesian_ocineb",
                "force_calls",
            ),
            (
                "UmaDaSoapOcinebCalls",
                "uma_09_parentdielsalder",
                "riemannian_soap_ocineb",
                "force_calls",
            ),
            (
                "UmaVinylCartOcinebCalls",
                "uma_14_vinyl_alcohol",
                "cartesian_ocineb",
                "force_calls",
            ),
            (
                "UmaVinylSoapOcinebCalls",
                "uma_14_vinyl_alcohol",
                "riemannian_soap_ocineb",
                "force_calls",
            ),
            (
                "UmaHcnRotSoapOcinebCalls",
                "uma_01_hcn_rot30",
                "riemannian_soap_ocineb",
                "force_calls",
            ),
            (
                "UmaHtwoCoRotCartOcinebCalls",
                "uma_03_h2co_rot30",
                "cartesian_ocineb",
                "force_calls",
            ),
            (
                "UmaHtwoCoRotSoapOcinebCalls",
                "uma_03_h2co_rot30",
                "riemannian_soap_ocineb",
                "force_calls",
            ),
            (
                "UmaHtwoCoRotAceOcinebCalls",
                "uma_03_h2co_rot30",
                "riemannian_ace_ocineb",
                "force_calls",
            ),
            (
                "UmaHnccsCartOcinebCalls",
                "uma_19_hnccs",
                "cartesian_ocineb",
                "force_calls",
            ),
            (
                "UmaClaisenSoapOcinebHandoff",
                "uma_17_claisen",
                "riemannian_soap_ocineb",
                "handoff_step",
            ),
            (
                "UmaClaisenSoapOcinebCalls",
                "uma_17_claisen",
                "riemannian_soap_ocineb",
                "force_calls",
            ),
        ]
        for macro, sname, meth, col in oc_map:
            v = _oc(sname, meth, col)
            if v is not None:
                extra.append(f"\\newcommand{{\\{macro}}}{{{v:.0f}}}")

    if rgmin_df is not None and not rgmin_df.empty:
        for solver_key, prefix in [
            ("lbfgs_euclidean", "RgminEucl"),
            ("lbfgs_lindh", "RgminLindh"),
            ("lbfgs_soap_precon", "RgminSoapPrecon"),
            ("lbfgs_morse_precon", "RgminMorsePrecon"),
            ("rlbfgs_rigid", "RgminRigidRlbfgs"),
            ("rlbfgs_soap_manifold", "RgminSoapManifold"),
            ("rlbfgs_morse_manifold", "RgminMorseManifold"),
        ]:
            sub = rgmin_df[rgmin_df["solver"] == solver_key]
            if not sub.empty:
                extra.append(
                    f"\\newcommand{{\\{prefix}Conv}}{{{int(sub['converged'].sum())}}}"
                )
                extra.append(f"\\newcommand{{\\{prefix}Total}}{{{len(sub)}}}")
                conv_sub = sub[sub["converged"] == True]  # noqa: E712
                med = (
                    float(conv_sub["evals"].median())
                    if not conv_sub.empty
                    else float(sub["evals"].median())
                )
                med_str = (
                    f"{med:.1f}" if abs(med - round(med)) > 1e-6 else f"{round(med)}"
                )
                extra.append(f"\\newcommand{{\\{prefix}MedEvals}}{{{med_str}}}")
                extra.append(
                    f"\\newcommand{{\\{prefix}TotEvals}}{{{int(sub['evals'].sum())}}}"
                )
                if "wall_ms" in sub.columns:
                    extra.append(
                        f"\\newcommand{{\\{prefix}MedMs}}{{{float(sub['wall_ms'].median()):.1f}}}"
                    )

    if ab_df is not None and not ab_df.empty:
        for vkey, prefix in [
            ("simple_ew_high", "TablSimple"),
            ("improved_ew_high", "TablImproved"),
            ("spline_ew_high", "TablSpline"),
            ("improved_uniform", "TablUniform"),
            ("improved_ew_low", "TablEwLow"),
            ("improved_dneb", "TablDneb"),
        ]:
            sub = ab_df[ab_df["variant"] == vkey]
            if not sub.empty:
                ok_mask = (sub["converged"] == True) & ~(  # noqa: E712
                    sub["system"].str.contains("17_claisen")
                    & (sub["barrier_eV"] > 1.80)
                )
                extra.append(f"\\newcommand{{\\{prefix}Conv}}{{{int(ok_mask.sum())}}}")
                extra.append(f"\\newcommand{{\\{prefix}Total}}{{{len(sub)}}}")
                med = (
                    float(sub[ok_mask]["force_calls"].median())
                    if ok_mask.any()
                    else float(sub["force_calls"].median())
                )
                extra.append(f"\\newcommand{{\\{prefix}MedCalls}}{{{med:.0f}}}")

    if syl_df is not None and not syl_df.empty:
        extra.append(f"\\newcommand{{\\SylvesterChecked}}{{{len(syl_df)}}}")
        extra.append(
            f"\\newcommand{{\\SylvesterMatched}}{{{int(syl_df['sylvester_match'].sum())}}}"
        )
        extra.append(
            f"\\newcommand{{\\SylvesterMaxCondRatio}}{{{float(syl_df['cond_ratio'].max()):.1f}}}"
        )
    if ms_df is not None and not ms_df.empty:
        for pkey, prefix in [
            ("cartesian_random", "MsCart"),
            ("cartesian_deflated", "MsCartDefl"),
            ("riemannian_g_inv", "MsRiem"),
            ("riemannian_deflated", "MsDefl"),
        ]:
            sub = ms_df[ms_df["policy"] == pkey]
            if not sub.empty:
                extra.append(
                    f"\\newcommand{{\\{prefix}Unique}}{{{int(sub['cum_unique_mechanisms'].max())}}}"
                )
                extra.append(
                    f"\\newcommand{{\\{prefix}IndexOne}}{{{int(sub['is_index1'].sum())}}}"
                )
                extra.append(
                    f"\\newcommand{{\\{prefix}TotalCalls}}{{{int(sub['cum_force_calls'].max())}}}"
                )

    if gpr_desc_df is not None and not gpr_desc_df.empty:
        extra.append(
            "% --- Paired GPRidge vs GPRidge + rgdesc SOAP (Baker-24, UMA-S-1.1) ---"
        )
        rcol = "reaction" if "reaction" in gpr_desc_df.columns else "label"
        piv = gpr_desc_df.pivot(index=rcol, columns="arm", values="converged").fillna(
            False
        )
        both3 = piv[
            piv["vanilla_pair"] & piv["rgdesc_soap_resid"] & piv["rgdesc_soap_matern52"]
        ].index
        sub3 = gpr_desc_df[gpr_desc_df[rcol].isin(both3)]
        c_piv = sub3.pivot(index=rcol, columns="arm", values="oracle_calls")
        extra.append(f"\\newcommand{{\\GprDescConvCount}}{{{len(both3)}}}")
        extra.append(
            f"\\newcommand{{\\GprDescVanillaSum}}{{{int(c_piv['vanilla_pair'].sum())}}}"
        )
        extra.append(
            f"\\newcommand{{\\GprDescVanillaMean}}{{{c_piv['vanilla_pair'].mean():.1f}}}"
        )
        extra.append(
            f"\\newcommand{{\\GprDescSeSum}}{{{int(c_piv['rgdesc_soap_resid'].sum())}}}"
        )
        extra.append(
            f"\\newcommand{{\\GprDescSeMean}}{{{c_piv['rgdesc_soap_resid'].mean():.1f}}}"
        )
        extra.append(
            f"\\newcommand{{\\GprDescMaternSum}}{{{int(c_piv['rgdesc_soap_matern52'].sum())}}}"
        )
        extra.append(
            f"\\newcommand{{\\GprDescMaternMean}}{{{c_piv['rgdesc_soap_matern52'].mean():.1f}}}"
        )
        hard = c_piv[c_piv["vanilla_pair"] >= 30]
        extra.append(
            f"\\newcommand{{\\GprDescHardVanillaSum}}{{{int(hard['vanilla_pair'].sum())}}}"
        )
        extra.append(
            f"\\newcommand{{\\GprDescHardMaternSum}}{{{int(hard['rgdesc_soap_matern52'].sum())}}}"
        )
        full_piv = gpr_desc_df.pivot(index=rcol, columns="arm", values="oracle_calls")
        for rxn, arm, macro in [
            ("03_h2co", "vanilla_pair", "GprDescHtwoCoVan"),
            ("03_h2co", "rgdesc_soap_resid", "GprDescHtwoCoSe"),
            ("03_h2co", "rgdesc_soap_matern52", "GprDescHtwoCoMatern"),
            ("09_parentdielsalder", "vanilla_pair", "GprDescDaVan"),
            ("09_parentdielsalder", "rgdesc_soap_resid", "GprDescDaSe"),
            ("09_parentdielsalder", "rgdesc_soap_matern52", "GprDescDaMatern"),
            ("23_hcn_h2", "vanilla_pair", "GprDescHcnHtwoVan"),
            ("23_hcn_h2", "rgdesc_soap_resid", "GprDescHcnHtwoSe"),
            ("23_hcn_h2", "rgdesc_soap_matern52", "GprDescHcnHtwoMatern"),
            ("05_cyclopropyl", "vanilla_pair", "GprDescCycloVan"),
            ("05_cyclopropyl", "rgdesc_soap_resid", "GprDescCycloSe"),
            ("05_cyclopropyl", "rgdesc_soap_matern52", "GprDescCycloMatern"),
            ("08_formyloxyethyl", "vanilla_pair", "GprDescFormylVan"),
            ("08_formyloxyethyl", "rgdesc_soap_matern52", "GprDescFormylMatern"),
            ("10_tetrazine", "vanilla_pair", "GprDescTetrazineVan"),
            ("10_tetrazine", "rgdesc_soap_matern52", "GprDescTetrazineMatern"),
            ("17_claisen", "vanilla_pair", "GprDescClaisenVan"),
            ("17_claisen", "rgdesc_soap_resid", "GprDescClaisenSe"),
            ("17_claisen", "rgdesc_soap_matern52", "GprDescClaisenMatern"),
        ]:
            if (
                rxn in full_piv.index
                and arm in full_piv.columns
                and pd.notna(full_piv.loc[rxn, arm])
            ):
                extra.append(
                    f"\\newcommand{{\\{macro}}}{{{int(full_piv.loc[rxn, arm])}}}"
                )
        if "wall_s" in sub3.columns:
            w_piv = sub3.pivot(index=rcol, columns="arm", values="wall_s")
            v_wall = float(w_piv["vanilla_pair"].sum())
            se_wall = float(w_piv["rgdesc_soap_resid"].sum())
            m_wall = float(w_piv["rgdesc_soap_matern52"].sum())
            extra.append(f"\\newcommand{{\\GprDescVanillaWallS}}{{{v_wall:.1f}}}")
            extra.append(f"\\newcommand{{\\GprDescSeWallS}}{{{se_wall:.1f}}}")
            extra.append(f"\\newcommand{{\\GprDescMaternWallS}}{{{m_wall:.1f}}}")
            extra.append(
                f"\\newcommand{{\\GprDescWallRatio}}{{{m_wall / max(v_wall, 1e-9):.2f}}}"
            )
        if paths_dir is not None and paths_dir.exists():
            extra.append(
                f"\\newcommand{{\\GprDescTotalTraj}}{{{len(list(paths_dir.glob('*.con')))}}}"
            )

    # Spectral Bochner-Matern pullback kernel macros
    spec_p = macros_path.parent / "csv" / "spectral_kernel_bench.csv"
    if spec_p.exists():
        sdf = pd.read_csv(spec_p)
        extra.append("% --- Spectral Bochner-Matern pullback kernel macros ---")
        spec_map = [
            ("uma_17_claisen", "cart_matern52", "SpecClaisenCart"),
            ("uma_17_claisen", "se_pullback_raw", "SpecClaisenSe"),
            ("uma_17_claisen", "matern52_pullback_raw", "SpecClaisenRawMFive"),
            ("uma_17_claisen", "matern72_pullback_raw", "SpecClaisenRawMSeven"),
            ("uma_17_claisen", "matern52_spectral", "SpecClaisenMFive"),
            ("uma_17_claisen", "matern72_spectral", "SpecClaisenMSeven"),
            ("uma_09_parentdielsalder", "cart_matern52", "SpecDaCart"),
            ("uma_09_parentdielsalder", "se_pullback_raw", "SpecDaSe"),
            ("uma_09_parentdielsalder", "matern52_pullback_raw", "SpecDaRawMFive"),
            ("uma_09_parentdielsalder", "matern72_pullback_raw", "SpecDaRawMSeven"),
            ("uma_09_parentdielsalder", "matern52_spectral", "SpecDaMFive"),
            ("uma_09_parentdielsalder", "matern72_spectral", "SpecDaMSeven"),
        ]
        for sys_name, var, pref in spec_map:
            hit = sdf[(sdf["system"] == sys_name) & (sdf["variant"] == var)]
            if not hit.empty:
                row = hit.iloc[0]
                extra.append(
                    f"\\newcommand{{\\{pref}E}}{{{float(row['loo_e_mae_meV']):.1f}}}"
                )
                extra.append(
                    f"\\newcommand{{\\{pref}F}}{{{float(row['loo_f_mae_eV_A']):.4f}}}"
                )
                extra.append(f"\\newcommand{{\\{pref}Rank}}{{{int(row['rank_eff'])}}}")
                extra.append(f"\\newcommand{{\\{pref}Dim}}{{{int(row['total_dim'])}}}")

    # Rigid endpoint rotation sweep (0..180 deg) macros
    rot_p = macros_path.parent / "csv" / "rotation_invariance_sweep.csv"
    if rot_p.exists():
        rdf = pd.read_csv(rot_p)
        if not rdf.empty:
            extra.append("% --- Rigid endpoint rotation sweep (0..180 deg) macros ---")
            for mkey, pref in [
                ("cartesian_cineb", "RotSweepCart"),
                ("cartesian_kabsch", "RotSweepKabsch"),
                ("soap_oas", "RotSweepSoap"),
                ("morse_oas", "RotSweepMorse"),
            ]:
                sub = rdf[rdf["method"] == mkey]
                if not sub.empty:
                    conv = sub[sub["converged"] == True]  # noqa: E712
                    extra.append(f"\\newcommand{{\\{pref}Conv}}{{{len(conv)}}}")
                    extra.append(f"\\newcommand{{\\{pref}Total}}{{{len(sub)}}}")
                    if not conv.empty:
                        extra.append(
                            f"\\newcommand{{\\{pref}MedCalls}}{{{float(conv['force_calls'].median()):.0f}}}"
                        )
                for sys_k, spref in [("uma_01_hcn", "Hcn"), ("uma_03_h2co", "HtwoCo")]:
                    ssub = sub[sub["system"] == sys_k]
                    if not ssub.empty:
                        sconv = ssub[ssub["converged"] == True]  # noqa: E712
                        extra.append(
                            f"\\newcommand{{\\{pref}{spref}Conv}}{{{len(sconv)}}}"
                        )
                        extra.append(
                            f"\\newcommand{{\\{pref}{spref}Total}}{{{len(ssub)}}}"
                        )
                        if not sconv.empty:
                            extra.append(
                                f"\\newcommand{{\\{pref}{spref}MinCalls}}{{{int(sconv['force_calls'].min())}}}"
                            )
                            extra.append(
                                f"\\newcommand{{\\{pref}{spref}MaxCalls}}{{{int(sconv['force_calls'].max())}}}"
                            )

    # Claisen IRC connectivity audit macros
    irc_p = macros_path.parent / "csv" / "claisen_irc_verify.csv"
    if irc_p.exists():
        idf = pd.read_csv(irc_p)
        if not idf.empty:
            extra.append("% --- Claisen IRC connectivity verification macros ---")
            for src_key, pref in [
                ("soap_oas_saddle", "ClaisenIrcSoap"),
                ("ace_oas_saddle", "ClaisenIrcAce"),
                ("morse_oas_saddle", "ClaisenIrcMorse"),
                ("cartesian_saddle", "ClaisenIrcCart"),
            ]:
                hit = idf[idf["saddle_source"] == src_key]
                if not hit.empty:
                    r = hit.iloc[0]
                    extra.append(
                        f"\\newcommand{{\\{pref}Barrier}}{{{float(r['barrier_eV']):.3f}}}"
                    )
                    extra.append(
                        f"\\newcommand{{\\{pref}Lam}}{{{float(r['lambda0']):.3f}}}"
                    )
                    extra.append(
                        f"\\newcommand{{\\{pref}Nneg}}{{{int(r['n_neg_eig'])}}}"
                    )
                    extra.append(
                        f"\\newcommand{{\\{pref}CtwoOfive}}{{{float(r['c2_o5_ts']):.2f}}}"
                    )
                    extra.append(
                        f"\\newcommand{{\\{pref}CzeroCfour}}{{{float(r['c0_c4_ts']):.2f}}}"
                    )
                    extra.append(
                        f"\\newcommand{{\\{pref}Connects}}{{{'Yes' if bool(r['connects_reactant_product']) else 'No'}}}"
                    )

    macros_path.write_text(existing + "\n".join(extra) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--macros-only", action="store_true")
    args = parser.parse_args()

    apply_style(NAT_COMP_SCI)
    csv_dir = args.results / "csv"
    fig_dir = args.results / "figures"
    paths_dir = args.results / "paths"
    fig_dir.mkdir(parents=True, exist_ok=True)

    mlip = pd.read_csv(csv_dir / "mlip_neb.csv")
    ocineb_p = csv_dir / "mlip_ocineb.csv"
    ocineb = pd.read_csv(ocineb_p) if ocineb_p.exists() else None
    gpridge_p = csv_dir / "gpridge_baker_ref.csv"
    gpridge = pd.read_csv(gpridge_p) if gpridge_p.exists() else None
    gpr_sparse = pd.read_csv(csv_dir / "gpridge_sparse_soap.csv")
    rgmin_p = csv_dir / "rgmin_descriptor_relax.csv"
    rgmin_df = pd.read_csv(rgmin_p) if rgmin_p.exists() else None
    ab_p = csv_dir / "descriptor_tangent_ablation.csv"
    ab_df = pd.read_csv(ab_p) if ab_p.exists() else None
    syl_p = csv_dir / "sylvester_minmode_verify.csv"
    syl_df = pd.read_csv(syl_p) if syl_p.exists() else None
    ms_p = csv_dir / "multisaddle_lj7_akmc.csv"
    ms_df = pd.read_csv(ms_p) if ms_p.exists() else None
    gpr_desc_p = csv_dir / "gpridge_descriptors_all_uma.csv"
    gpr_desc_df = pd.read_csv(gpr_desc_p) if gpr_desc_p.exists() else None

    if not args.macros_only:
        plot_benchmark_profiles(
            mlip, ocineb, gpridge, fig_dir / "fig_benchmark_profiles.pdf"
        )
        plot_mlip_claisen_strip(paths_dir, fig_dir / "fig_mlip_claisen_strip.pdf")
        plot_claisen_landscape(
            paths_dir, csv_dir, fig_dir / "fig_claisen_landscape.pdf"
        )
        plot_claisen_bonds(paths_dir, fig_dir / "fig_claisen_bonds.pdf")
        plot_reaction_map(
            paths_dir,
            fig_dir / "fig_claisen_map.pdf",
            "uma_17_claisen_soap_lbfgs_idpp.con",
            [
                "uma_17_claisen_ace_lbfgs_idpp.con",
                "uma_17_claisen_morse_pair_lbfgs_idpp.con",
                "uma_17_claisen_riemannian_soap_metric_ocineb_idpp.con",
            ],
            "Claisen rearrangement, SOAP metric",
            reference=(
                "Cartesian band, highest image",
                "uma_17_claisen_cartesian_cineb_idpp.con",
                "dissociated pair",
            ),
        )
        plot_reaction_map(
            paths_dir,
            fig_dir / "fig_dielsalder_map.pdf",
            "uma_09_parentdielsalder_soap_lbfgs_idpp.con",
            [
                "uma_09_parentdielsalder_ace_lbfgs_idpp.con",
                "uma_09_parentdielsalder_morse_pair_lbfgs_idpp.con",
                "uma_09_parentdielsalder_cartesian_cineb_idpp.con",
                "uma_09_parentdielsalder_riemannian_soap_ocineb_idpp.con",
                "uma_09_parentdielsalder_cartesian_ocineb_idpp.con",
            ],
            "Diels–Alder cycloaddition, SOAP metric",
        )
        plot_mlip_bonding_atlas(paths_dir, fig_dir / "fig_mlip_bonding_atlas.pdf")
        if gpridge is not None:
            plot_ocineb_gpridge_ladder(
                mlip,
                ocineb,
                gpridge,
                gpr_sparse,
                fig_dir / "fig_ocineb_gpridge_ladder.pdf",
            )
        if rgmin_df is not None and not rgmin_df.empty:
            plot_rgmin_relax(rgmin_df, fig_dir / "fig_rgmin_relax.pdf")
        if ab_df is not None and not ab_df.empty:
            plot_tangent_ablation(ab_df, fig_dir / "fig_tangent_ablation.pdf")
        if (syl_df is not None and not syl_df.empty) or (
            ms_df is not None and not ms_df.empty
        ):
            seeds_p = csv_dir / "multisaddle_lj7_seeds.csv"
            seeds_df = pd.read_csv(seeds_p) if seeds_p.exists() else None
            plot_multisaddle_akmc(
                syl_df, ms_df, fig_dir / "fig_multisaddle_akmc.pdf", seeds_df
            )
    append_ocineb_gpridge_macros(
        ocineb,
        gpridge,
        rgmin_df,
        ab_df,
        syl_df,
        ms_df,
        args.results / "macros.tex",
        gpr_desc_df=gpr_desc_df,
        paths_dir=paths_dir,
    )
    print(f"Wrote advanced figures/macros in {args.results}")


if __name__ == "__main__":
    main()
