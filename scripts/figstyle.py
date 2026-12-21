"""One style for the Python figures: page preset, type face and colours.

Every figure script imports its journal preset and its colours from here, so
a label has the same colour in every figure. ``scripts/stats/common.R``
carries the same hex values for the figures drawn in R; change both together.

A colour is bound to what the label means:

  charts        Cartesian, SOAP, ACE, Morse-pair, and the Kabsch-aligned
                Cartesian baseline
  descriptors   a second SOAP size, inverse distance, Steinhardt
  potentials    UMA-S-1.1, PET-MAD
  schemes       CI-NEB, OCI-NEB, metric OCI-NEB
"""

from __future__ import annotations

import os
from pathlib import Path

from chemparseplot.plot.journal import JournalPreset, cm
from chemparseplot.plot.palette import RUHI_COLORS
from matplotlib import font_manager

# The R figures are set in Helvetica, which fontconfig resolves to its metric
# clone Liberation Sans. The same face is registered here when it is installed,
# whether or not the font cache of matplotlib has seen it.
SANS = "Liberation Sans"


def _register_sans() -> None:
    known = {font.name for font in font_manager.fontManager.ttflist}
    if SANS in known:
        return
    # Beyond the directories matplotlib scans: the per-user font directory by
    # name (matplotlib follows XDG_DATA_HOME, which a batch environment may
    # point elsewhere), the EESSI compatibility layer that the R figures take
    # the face from, and any directory named in FIGSTYLE_FONT_DIRS.
    roots = [
        Path.home() / ".local/share/fonts",
        Path.home() / ".fonts",
        Path("/usr/share/fonts"),
        *Path("/cvmfs/software.eessi.io/versions").glob("*/compat/linux/*/usr/share/fonts"),
        *(Path(d) for d in os.environ.get("FIGSTYLE_FONT_DIRS", "").split(os.pathsep) if d),
    ]
    paths = [Path(path) for path in font_manager.findSystemFonts(fontext="ttf")]
    for root in roots:
        if root.is_dir():
            paths.extend(root.rglob("LiberationSans-*.ttf"))
    for path in paths:
        if path.name.startswith("LiberationSans-") and path.is_file():
            try:
                font_manager.fontManager.addfont(str(path))
            except (OSError, RuntimeError):
                continue


_register_sans()

NAT_COMP_SCI = JournalPreset(
    key="natcompsci",
    name="Nature Computational Science",
    widths={"single": cm(8.9), "double": cm(17.8)},
    max_height=cm(23.0),
    class_sizes=(8.5, 7.5, 6.5),
    min_text=5.5,
    min_line=0.5,
    raster_dpi=600,
    fonts=(SANS, "Helvetica", "Arial"),
    panel_label="{}",
    sources=(
        "https://www.nature.com/natcomputsci/submission-guidelines/preparing-your-submission",
    ),
)

COLOURS = {
    # Charts.
    "Cartesian": RUHI_COLORS["magenta"],  # #D81B60
    "SOAP": RUHI_COLORS["teal"],  # #004D40
    "ACE": RUHI_COLORS["sky"],  # #1E88E5
    "Morse-pair": RUHI_COLORS["coral"],  # #FF655D
    "Kabsch-aligned": "#8A8A8A",
    # Further descriptor families.
    "SOAP (second size)": "#4DB6AC",
    "Inverse distance": "#1A237E",
    "Steinhardt": "#3E2723",
    # Potentials.
    "UMA-S-1.1": "#5E35B1",
    "PET-MAD": "#E69F00",
    # Schemes.
    "CI-NEB": "#4E5D6C",
    "OCI-NEB": "#A1887F",
    "Metric OCI-NEB": "#7CB342",
}

CARTESIAN = COLOURS["Cartesian"]
SOAP = COLOURS["SOAP"]
SOAP_LIGHT = COLOURS["SOAP (second size)"]
ACE = COLOURS["ACE"]
MORSE = COLOURS["Morse-pair"]
KABSCH = COLOURS["Kabsch-aligned"]
INV_DIST = COLOURS["Inverse distance"]
STEINHARDT = COLOURS["Steinhardt"]

# Neutral ink for reference lines and annotations: it names no method.
INK = "#191919"
NEUTRAL = "#4E5D6C"

# Chart key of the result tables to its label and colour.
CHART = {
    "soap": ("SOAP", SOAP),
    "ace": ("ACE", ACE),
    "morse_pair": ("Morse-pair", MORSE),
    "inv_dist": ("Inverse distance", INV_DIST),
}

# Single-ended search policies on LJ7: key, label, colour, line style, and
# whether the curve is one of the main ones. The metric dimer runs in the SOAP
# metric and takes the SOAP colours; the Euclidean dimer launched along
# metric-shaped directions is neutral, and the random Cartesian launch takes
# the Cartesian colour. The deflated metric dimer is dashed, so the curve of
# the plain metric dimer shows through where the two coincide.
MULTISADDLE_POLICIES = [
    ("cartesian_random", "Cartesian, random", CARTESIAN, "--", True),
    ("metric_dimer", "metric dimer", SOAP, "-", True),
    (
        "metric_dimer_deflated",
        r"metric dimer + $G_\lambda$-orth. deflation",
        SOAP_LIGHT,
        (0, (4, 2)),
        True,
    ),
    ("riemannian_g_inv", r"$G_\lambda^{-1}$-shaped launch", NEUTRAL, "-", False),
    (
        "riemannian_deflated",
        r"$G_\lambda^{-1}$-shaped launch + deflation",
        NEUTRAL,
        ":",
        False,
    ),
]


def tidy_atlas(fig, cases) -> None:
    """Letter the rows of a bonding atlas as the other figures letter panels.

    ``plot_bonding_atlas`` writes each row title as "(a) title" in bold and
    prints "n/r" where a pair has no bond order on record. Here the row gets
    a bold lowercase letter without parentheses and a title in regular
    weight, and a pair without a recorded order shows its distance alone.
    """
    titles = {
        f"({letter}) {case['title']}": (letter, case["title"])
        for letter, case in zip("abcdefgh", cases)
    }
    for txt in list(fig.texts):
        text = txt.get_text()
        if text.endswith(" / n/r"):
            txt.set_text(text.removesuffix(" / n/r"))
        if text not in titles:
            continue
        letter, title = titles[text]
        x, y = txt.get_position()
        size = txt.get_fontsize()
        txt.set_text(letter)
        fig.text(
            x + 1.5 * size / (fig.get_figwidth() * 72),
            y,
            title,
            fontsize=size,
            color=txt.get_color(),
            va="baseline",
        )


def zero_based_bonds(frame, pairs, orders) -> tuple[dict, list]:
    """Atom labels and bond annotations numbered from zero.

    ``pairs`` and the keys of ``orders`` count atoms from one, as
    ``changed_bonds`` and the bond-order readers do; the labels count from
    zero, as the text and the tables do.
    """
    labels, bonds = {}, []
    for a, b in pairs:
        i, j = a - 1, b - 1
        labels[i] = f"{frame[i].symbol}{i}"
        labels[j] = f"{frame[j].symbol}{j}"
        bonds.append(
            {
                "atom_i": a,
                "atom_j": b,
                "label": f"{labels[i]}\u2013{labels[j]}",
                "distance_A": float(frame.get_distance(i, j)),
                "wbo": orders.get(tuple(sorted((a, b)))),
            }
        )
    return labels, bonds
