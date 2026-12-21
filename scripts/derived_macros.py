#!/usr/bin/env python3
"""Write LaTeX macros for ratios and differences quoted in the manuscript text.

Every number the prose quotes from the MLIP NEB, rotation sweep, Claisen IRC
and local relaxation benchmarks is computed here from the result CSVs, so the
text cannot drift from the data. Output: results/derived_macros.tex.
"""

from __future__ import annotations

import argparse
import csv
from decimal import ROUND_HALF_UP, Decimal
import json
import math
import re
import statistics
from pathlib import Path

LETTERS = "ABCDEFGHIJKL"
TASK_TEX = {
    "01_hcn": "HCN",
    "03_h2co": r"H\textsubscript{2}CO",
    "09_parentdielsalder": "Diels--Alder",
    "14_vinyl_alcohol": "vinyl alcohol",
    "17_claisen": "Claisen",
    "19_hnccs": "HNCCS",
}


def rows(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def truthy(v: str) -> bool:
    return v.strip().lower() == "true"


def macro(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def mlip_macros(csv_dir: Path) -> list[str]:
    data = rows(csv_dir / "mlip_neb.csv")

    def pick(system: str, method: str, desc: str = "none") -> dict[str, str]:
        hits = [
            r
            for r in data
            if r["system"] == system
            and r["method"] == method
            and r["descriptor"] == desc
        ]
        if len(hits) != 1:
            raise SystemExit(
                f"expected one row for {system}/{method}/{desc}, got {len(hits)}"
            )
        return hits[0]

    out = []
    for key, system in [
        ("UmaHtwoCo", "uma_03_h2co"),
        ("UmaDa", "uma_09_parentdielsalder"),
        ("UmaHcn", "uma_01_hcn"),
        ("MetaDa", "metatomic_09_parentdielsalder"),
    ]:
        cart = pick(system, "cartesian_cineb")
        cart_calls = int(cart["force_calls"])
        out.append(
            macro(f"{key}CartConverged", "Yes" if truthy(cart["converged"]) else "No")
        )
        out.append(macro(f"{key}CartCallsRaw", str(cart_calls)))
        for dkey, desc in [("Soap", "soap"), ("Ace", "ace"), ("Morse", "morse_pair")]:
            r = pick(system, "descriptor_cineb", desc)
            ratio = cart_calls / int(r["force_calls"])
            out.append(macro(f"{key}{dkey}CallsRaw", r["force_calls"]))
            out.append(macro(f"{key}{dkey}CutRatio", f"{ratio:.1f}"))
            out.append(
                macro(
                    f"{key}{dkey}Converged", "Yes" if truthy(r["converged"]) else "No"
                )
            )
        ratios = [
            cart_calls / int(pick(system, "descriptor_cineb", d)["force_calls"])
            for d in ("soap", "ace", "morse_pair")
        ]
        out.append(macro(f"{key}CutRatioMin", f"{min(ratios):.1f}"))
        out.append(macro(f"{key}CutRatioMax", f"{max(ratios):.1f}"))
    riem = [r for r in data if r["method"] == "descriptor_cineb"]
    cert = [r for r in riem if truthy(r["converged"]) and r["saddle_index"] == "1"]
    out.append(macro("MlipRiemCertified", str(len(cert))))
    out.append(macro("MlipRiemAll", str(len(riem))))
    uma_riem = [r for r in riem if r["system"].startswith("uma_")]
    uma_cert = [r for r in cert if r["system"].startswith("uma_")]
    out.append(macro("MlipUmaRiemCertified", str(len(uma_cert))))
    out.append(macro("MlipUmaRiemAll", str(len(uma_riem))))
    # Count Cartesian runs converging to the concerted/reference saddle (within 0.05 eV of Riemannian median).
    cart_rows = [r for r in data if r["method"] == "cartesian_cineb"]
    riem_by_sys: dict[str, list[float]] = {}
    for r in cert:
        riem_by_sys.setdefault(r["system"], []).append(float(r["barrier"]))
    cart_concerted = 0
    matched_pairs = 0
    riem_fewer = 0
    for r in cart_rows:
        if not (truthy(r["converged"]) and r["saddle_index"] == "1"):
            continue
        refs = sorted(riem_by_sys.get(r["system"], []))
        if refs:
            ref_b = refs[len(refs) // 2]
            if abs(float(r["barrier"]) - ref_b) <= 0.05:
                cart_concerted += 1
                # Matched comparisons: both bands certify the same saddle.
                for c in cert:
                    if c["system"] == r["system"]:
                        matched_pairs += 1
                        riem_fewer += int(c["force_calls"]) < int(r["force_calls"])
    out.append(macro("MlipCartConcertedConv", str(cart_concerted)))
    out.append(macro("MlipRiemMatchedPairs", str(matched_pairs)))
    out.append(macro("MlipRiemFewerCalls", str(riem_fewer)))
    # Geometric-mean call ratio on the matched comparisons, with and without
    # HCN, where full shrinkage gives all three charts the same band.
    for dkey, desc in [("Soap", "soap"), ("Ace", "ace"), ("Morse", "morse_pair")]:
        logs: dict[bool, list[float]] = {True: [], False: []}
        for r in cart_rows:
            if not (truthy(r["converged"]) and r["saddle_index"] == "1"):
                continue
            refs = sorted(riem_by_sys.get(r["system"], []))
            if not refs or abs(float(r["barrier"]) - refs[len(refs) // 2]) > 0.05:
                continue
            for c in cert:
                if c["system"] == r["system"] and c["descriptor"] == desc:
                    ratio = math.log(int(c["force_calls"]) / int(r["force_calls"]))
                    logs["_hcn" in r["system"]].append(ratio)
        every = logs[True] + logs[False]
        out.append(
            macro(
                f"Mlip{dkey}MatchedGeoRatio", f"{math.exp(statistics.fmean(every)):.2f}"
            )
        )
        out.append(macro(f"Mlip{dkey}MatchedPairs", str(len(every))))
        out.append(
            macro(
                f"Mlip{dkey}NoHcnGeoRatio",
                f"{math.exp(statistics.fmean(logs[False])):.2f}",
            )
        )
        out.append(macro(f"Mlip{dkey}NoHcnPairs", str(len(logs[False]))))
    # Curvature range of the certified concerted Claisen TS across the three charts.
    for key, system in [
        ("UmaClaisen", "uma_17_claisen"),
        ("MetaClaisen", "metatomic_17_claisen"),
    ]:
        lams = [
            float(r["lambda0"])
            for r in riem
            if r["system"] == system
            and truthy(r["converged"])
            and r["saddle_index"] == "1"
        ]
        out.append(macro(f"{key}RiemLamLo", f"{min(lams):.2f}"))
        out.append(macro(f"{key}RiemLamHi", f"{max(lams):.2f}"))
    return out


MLIP_TABLE_ROWS = [
    (r"01 HCN ($0^\circ$)", "01_hcn"),
    (r"01 HCN ($30^\circ$)", "01_hcn_rot30"),
    (r"03 $\mathrm{H_2CO}$ ($0^\circ$)", "03_h2co"),
    (r"03 $\mathrm{H_2CO}$ ($30^\circ$)", "03_h2co_rot30"),
    (r"14 Vinyl alc. ($0^\circ$)", "14_vinyl_alcohol"),
    (r"14 Vinyl alc. ($30^\circ$)", "14_vinyl_alcohol_rot30"),
    ("19 HNCCS", "19_hnccs"),
    ("09 Diels--Alder (16 at.)", "09_parentdielsalder"),
    ("17 Claisen (14 at.)", "17_claisen"),
]


def mlip_table_macros(csv_dir: Path) -> list[str]:
    """Body of the Extended Data MLIP force-call table (UMA then PET-MAD columns).

    An asterisk marks a band that did not converge. A dagger marks the UMA
    Claisen Cartesian saddle when its IRC does not join the Baker endpoints.
    The cheapest certified band per reaction and potential is bold (ties all
    bold); a daggered saddle is not a candidate.
    """
    data = rows(csv_dir / "mlip_neb.csv")
    irc = {r["saddle_source"]: r for r in rows(csv_dir / "claisen_irc_verify.csv")}
    cart_irc = irc.get("cartesian_saddle")
    cart_disconnected = cart_irc is not None and not truthy(
        cart_irc["connects_reactant_product"]
    )
    cols = [
        ("cartesian_cineb", "none"),
        ("descriptor_cineb", "soap"),
        ("descriptor_cineb", "ace"),
        ("descriptor_cineb", "morse_pair"),
    ]
    body = []
    for label, task in MLIP_TABLE_ROWS:
        cells = [label]
        for backend in ("uma", "metatomic"):
            picked = []
            for method, desc in cols:
                key = (f"{backend}_{task}", method, desc)
                hits = [
                    r
                    for r in data
                    if (r["system"], r["method"], r["descriptor"]) == key
                ]
                if len(hits) != 1:
                    raise SystemExit(f"expected one mlip_neb row for {key}")
                r = hits[0]
                ok = truthy(r["converged"])
                dagger = (
                    backend == "uma"
                    and task == "17_claisen"
                    and method == "cartesian_cineb"
                    and ok
                    and cart_disconnected
                )
                good = ok and r["saddle_index"] == "1" and not dagger
                picked.append((int(r["force_calls"]), ok, good, dagger))
            best = min((c for c, _, g, _ in picked if g), default=None)
            for calls, ok, good, dagger in picked:
                cell = bold_text(str(calls), good and calls == best)
                if not ok:
                    cell += "*"
                if dagger:
                    cell += r"$^\dagger$"
                cells.append(cell)
        body.append(" & ".join(cells) + r" \\")
    return [macro("MlipEdTableRows", "\n".join(body))]


def lam_text(v: float) -> str:
    """Curvature at two decimals, or three when it would otherwise round to near zero."""
    return f"{v:.3f}" if abs(v) < 0.1 else f"{v:.2f}"


MLIP_SI_LABELS = {
    "09_parentdielsalder": "09 Diels--Alder",
    "17_claisen": "17 Claisen",
}
MLIP_SI_METHODS = [
    ("cartesian_cineb", "none", "Cart. CI-NEB", "---"),
    ("cartesian_kabsch", "none", "Cart. Kabsch", "---"),
    ("descriptor_cineb", "soap", "Riem. CI-NEB", "SOAP"),
    ("descriptor_cineb", "ace", "Riem. CI-NEB", "ACE"),
    ("descriptor_cineb", "morse_pair", "Riem. CI-NEB", "Morse"),
]


def mlip_si_table_macros(csv_dir: Path) -> list[str]:
    """Body of the Supplementary full MLIP table: one row per run in mlip_neb.csv.

    The dagger marks the UMA Claisen Cartesian saddle when its IRC does not
    join the Baker endpoints; lambda_0 is blank for a band with no certified index.
    """
    data = rows(csv_dir / "mlip_neb.csv")
    irc = {r["saddle_source"]: r for r in rows(csv_dir / "claisen_irc_verify.csv")}
    cart_irc = irc.get("cartesian_saddle")
    cart_disconnected = cart_irc is not None and not truthy(
        cart_irc["connects_reactant_product"]
    )
    body = []
    for i, (backend, engine) in enumerate([("uma", "UMA"), ("metatomic", "PET-MAD")]):
        if i:
            body.append(r"\midrule")
        for ed_label, task in MLIP_TABLE_ROWS:
            label = MLIP_SI_LABELS.get(task, ed_label)
            for method, desc, mtxt, dtxt in MLIP_SI_METHODS:
                key = (f"{backend}_{task}", method, desc)
                hits = [
                    r
                    for r in data
                    if (r["system"], r["method"], r["descriptor"]) == key
                ]
                if not hits:
                    continue
                if len(hits) != 1:
                    raise SystemExit(f"expected one mlip_neb row for {key}")
                r = hits[0]
                ok = truthy(r["converged"])
                dagger = (
                    backend == "uma"
                    and task == "17_claisen"
                    and method == "cartesian_cineb"
                    and ok
                    and cart_disconnected
                )
                mark = r"$^\dagger$" if dagger else ""
                idx = r["saddle_index"]
                lam = "---" if idx == "NA" else f"${lam_text(float(r['lambda0']))}$"
                body.append(
                    f"{engine} & {label} & {mtxt} & {dtxt} & "
                    f"{'Yes' if ok else 'No'}{mark} & {r['force_calls']} & "
                    f"{float(r['barrier']):.3f} & {lam} & {idx}{mark if idx != 'NA' else ''} \\\\"
                )
    return [macro("MlipSiFullRows", "\n".join(body))]


ROT_SI_SYSTEMS = [("Hcn", "uma_01_hcn"), ("HtwoCo", "uma_03_h2co")]
ROT_SI_METHODS = ["cartesian_cineb", "cartesian_kabsch", "soap_oas", "morse_oas"]


def rotation_si_table_macros(csv_dir: Path) -> list[str]:
    """Body of the Supplementary rotation-sweep table (force calls per angle).

    The reference saddle of a system is the 0-degree OAS SOAP barrier at three
    decimals. An asterisk marks a run that did not converge; a double dagger
    marks a certified run on another saddle. The cheapest converged run on the
    reference saddle per angle and system is bold (ties all bold). The last row
    counts converged runs per column; the largest count per system is bold.
    """
    data = rows(csv_dir / "rotation_invariance_sweep.csv")

    def cell_of(system: str, angle: int, method: str) -> dict[str, str]:
        hits = [
            r
            for r in data
            if r["system"] == system
            and int(r["angle_deg"]) == angle
            and r["method"] == method
        ]
        if len(hits) != 1:
            raise SystemExit(f"expected one rotation row for {system}/{angle}/{method}")
        return hits[0]

    out = []
    ref = {}
    for skey, system in ROT_SI_SYSTEMS:
        r0 = cell_of(system, 0, "soap_oas")
        ref[system] = f"{float(r0['barrier']):.3f}"
        out.append(macro(f"Rot{skey}RefBarrier", ref[system]))
    angles = sorted(
        {int(r["angle_deg"]) for r in data if r["system"] == ROT_SI_SYSTEMS[0][1]}
    )
    body = []
    for angle in angles:
        cells = [f"${angle}^\\circ$"]
        for _, system in ROT_SI_SYSTEMS:
            picked = [cell_of(system, angle, m) for m in ROT_SI_METHODS]
            on_ref = [
                truthy(r["converged"]) and f"{float(r['barrier']):.3f}" == ref[system]
                for r in picked
            ]
            best = min(
                (int(r["force_calls"]) for r, o in zip(picked, on_ref) if o),
                default=None,
            )
            for r, o in zip(picked, on_ref):
                calls = int(r["force_calls"])
                txt = bold_text(str(calls), o and calls == best)
                if not truthy(r["converged"]):
                    txt += "*"
                elif not o:
                    txt += r"$^\ddagger$"
                cells.append(txt)
        body.append(" & ".join(cells) + r" \\")
    conv = ["Conv."]
    for _, system in ROT_SI_SYSTEMS:
        counts = []
        for m in ROT_SI_METHODS:
            sub = [r for r in data if r["system"] == system and r["method"] == m]
            counts.append((sum(truthy(r["converged"]) for r in sub), len(sub)))
        top = max(c for c, _ in counts)
        conv += [bold_text(f"{c}/{n}", c == top and c > 0) for c, n in counts]
    out.append(macro("RotSiRows", "\n".join(body)))
    out.append(macro("RotSiConvRow", " & ".join(conv) + r" \\"))
    alt = [
        r
        for r in data
        if r["system"] == "uma_03_h2co"
        and r["method"] == "soap_oas"
        and truthy(r["converged"])
        and r["saddle_index"] == "1"
        and f"{float(r['barrier']):.3f}" != ref["uma_03_h2co"]
    ]
    # Always defined, like RotHtwoCoSoapAltBarrier: a sweep with no rotated
    # start on another saddle reads "none".
    out.append(
        macro(
            "RotHtwoCoSoapAltLam",
            ", ".join(f"{float(r['lambda0']):.2f}" for r in alt) or "none",
        )
    )
    return out


NEB_SI_MODEL_ROWS = [
    # (label, method text, descriptor text, csv, keys (system, method, optimizer, init, descriptor))
    (
        "HCN model",
        "Cart. (L-BFGS / arc)",
        "---",
        "neb_comparison",
        [("hcn", "cartesian_cineb", "lbfgs", "arc", "none")],
    ),
    (
        "HCN model",
        "Riem. (L-BFGS / arc)",
        "SOAP",
        "neb_comparison",
        [("hcn", "descriptor_cineb", "lbfgs", "arc", "soap")],
    ),
    (
        "HCN model",
        "Riem. (L-BFGS / arc)",
        "Morse",
        "neb_comparison",
        [("hcn", "descriptor_cineb", "lbfgs", "arc", "morse_pair")],
    ),
    (
        "HCN model",
        "Riem. (L-BFGS / arc)",
        "ACE",
        "neb_comparison",
        [("hcn", "descriptor_cineb", "lbfgs", "arc", "ace")],
    ),
    (
        r"$\mathrm{LJ}_7$ ($0^\circ$)",
        "Cart. (L-BFGS / IDPP)",
        "---",
        "neb_comparison",
        [("lj7_clean", "cartesian_cineb", "lbfgs", "idpp", "none")],
    ),
    (
        r"$\mathrm{LJ}_7$ ($0^\circ$)",
        "Riem. (L-BFGS / geo)",
        "SOAP",
        "neb_comparison",
        [("lj7_clean", "descriptor_cineb", "lbfgs", "morse_geo", "soap")],
    ),
    (
        r"$\mathrm{LJ}_7$ ($45^\circ$)",
        "Cart. / Kabsch (L-BFGS)",
        "---",
        "neb_comparison",
        [
            ("lj7_rot45", "cartesian_cineb", "lbfgs", "linear", "none"),
            ("lj7_rot45", "cartesian_kabsch", "lbfgs", "linear", "none"),
        ],
    ),
    (
        r"$\mathrm{LJ}_7$ ($45^\circ$)",
        "Riem. (L-BFGS / lin.)",
        "SOAP / Morse",
        "neb_comparison",
        [
            ("lj7_rot45", "descriptor_cineb", "lbfgs", "linear", "soap"),
            ("lj7_rot45", "descriptor_cineb", "lbfgs", "linear", "morse_pair"),
        ],
    ),
    (
        r"$\mathrm{LJ}_7$ ($45^\circ$)",
        "Riem. (L-BFGS / lin.)",
        "ACE",
        "neb_comparison",
        [("lj7_rot45", "descriptor_cineb", "lbfgs", "linear", "ace")],
    ),
    (
        r"$\mathrm{Cu}(100)$ slab",
        "Cart. (L-BFGS / lin.)",
        "---",
        "neb_comparison",
        [("cu100_hop", "cartesian_cineb", "lbfgs", "linear", "none")],
    ),
    (
        r"$\mathrm{Cu}(100)$ slab",
        "Riem. (L-BFGS / lin.)",
        "SOAP / Morse",
        "neb_comparison",
        [
            ("cu100_hop", "descriptor_cineb", "lbfgs", "linear", "soap"),
            ("cu100_hop", "descriptor_cineb", "lbfgs", "linear", "morse_pair"),
        ],
    ),
    (
        r"xTB Vinyl ($0^\circ$)",
        "Cart. (L-BFGS / IDPP)",
        "---",
        "xtb_neb",
        [("xtb_vinyl_alcohol", "cartesian_cineb", "lbfgs", "idpp", "none")],
    ),
    (
        r"xTB Vinyl ($0^\circ$)",
        "Riem. (L-BFGS / IDPP)",
        "SOAP",
        "xtb_neb",
        [("xtb_vinyl_alcohol", "descriptor_cineb", "lbfgs", "idpp", "soap")],
    ),
]


def neb_si_model_table_macros(csv_dir: Path) -> list[str]:
    """Body of the Supplementary model-surface table (HCN, LJ7, Cu(100), xTB vinyl).

    Rows joining two runs show both convergence flags and call counts; the
    barrier, curvature and index are shown once when both runs agree at the
    printed precision. A band that did not converge has no barrier or curvature.
    The first CSV row per key is the default arm (later rows are ablations).
    """
    tables = {
        name: rows(csv_dir / f"{name}.csv") for name in ("neb_comparison", "xtb_neb")
    }

    def first(name: str, key: tuple[str, ...]) -> dict[str, str]:
        for r in tables[name]:
            if (
                r["system"],
                r["method"],
                r["optimizer"],
                r["init_kind"],
                r["descriptor"],
            ) == key:
                return r
        raise SystemExit(f"no {name} row for {key}")

    def joined(vals: list[str]) -> str:
        return vals[0] if len(set(vals)) == 1 else " / ".join(vals)

    body = []
    for label, mtxt, dtxt, name, keys in NEB_SI_MODEL_ROWS:
        runs = [first(name, k) for k in keys]
        oks = [truthy(r["converged"]) for r in runs]
        cert = [ok and r["saddle_index"] == "1" for ok, r in zip(oks, runs)]
        conv = " / ".join("Yes" if ok else "No" for ok in oks)
        calls = " / ".join(r["force_calls"] for r in runs)
        barrier = joined(
            [f"{float(r['barrier']):.3f}" if ok else "---" for ok, r in zip(oks, runs)]
        )
        lam = joined(
            [
                f"${lam_text(float(r['lambda0']))}$" if c else "---"
                for c, r in zip(cert, runs)
            ]
        )
        idx = joined([r["saddle_index"] if c else "NA" for c, r in zip(cert, runs)])
        body.append(
            f"{label} & {mtxt} & {dtxt} & {conv} & {calls} & {barrier} & {lam} & {idx} \\\\"
        )
    return [macro("NebSiModelRows", "\n".join(body))]


IRC_SI_ROWS = [
    ("soap_oas_saddle", "SOAP OAS"),
    ("ace_oas_saddle", "ACE OAS"),
    ("morse_oas_saddle", "Morse OAS"),
    ("cartesian_saddle", "Cartesian CI-NEB"),
]


def claisen_endpoint_energies(mlip_log: Path | None) -> tuple[float, float] | None:
    """UMA Claisen reactant and product energies (eV).

    Read from the mlip stage log when the workflow has just written it, and
    otherwise from the first and last beads of the archived UMA Claisen band,
    whose endpoints are the relaxed reactant and product of that stage.
    """
    if mlip_log is not None and mlip_log.exists():
        m = re.search(
            r"\[uma 17_claisen\].*?E_r=([-0-9.]+) eV E_p=([-0-9.]+) eV",
            mlip_log.read_text(),
        )
        if m:
            return float(m.group(1)), float(m.group(2))
    if mlip_log is None:
        return None
    band = mlip_log.parent.parent / "paths" / "uma_17_claisen_soap_lbfgs_idpp.con"
    if not band.exists():
        return None
    frames = con_frames(band)
    return frames[0][0], frames[-1][0]


def irc_si_table_macros(csv_dir: Path, mlip_log: Path | None) -> list[str]:
    """Supplementary Claisen IRC table body, the OAS saddle bond-length ranges
    quoted in the captions, and the Baker endpoint energies quoted in the prose."""
    data = {r["saddle_source"]: r for r in rows(csv_dir / "claisen_irc_verify.csv")}
    body = []
    for src, name in IRC_SI_ROWS:
        if src not in data:
            continue
        r = data[src]
        joins = truthy(r["connects_reactant_product"])
        body.append(
            f"{name} & {float(r['barrier_eV']):.3f} & ${lam_text(float(r['lambda0']))}$ & "
            f"{float(r['c2_o5_ts']):.2f} & {float(r['c0_c4_ts']):.2f} & "
            f"${float(r['e_plus_eV']):.3f}$ & ${float(r['e_minus_eV']):.3f}$ & "
            # Each branch is reported against the endpoint it lies closer to.
            f"{min(float(r['dmat_plus_to_r']), float(r['dmat_minus_to_r'])):.3f} & "
            f"{min(float(r['dmat_plus_to_p']), float(r['dmat_minus_to_p'])):.3f} & "
            f"{bold_text('Yes', True) if joins else 'No'} \\\\"
        )
    out = [macro("ClaisenIrcSiRows", "\n".join(body))]
    oas = [
        data[k]
        for k in ("soap_oas_saddle", "ace_oas_saddle", "morse_oas_saddle")
        if k in data
    ]
    for stem, col in [("CtwoOfive", "c2_o5_ts"), ("CzeroCfour", "c0_c4_ts")]:
        vals = sorted({f"{float(r[col]):.2f}" for r in oas}, key=float)
        out.append(macro(f"ClaisenIrcOas{stem}", "--".join(vals)))
    ends = claisen_endpoint_energies(mlip_log)
    if ends is not None:
        # The log prints four decimals; round the printed value half away from
        # zero so a trailing 5 does not depend on its binary representation.
        for name, value in zip(("Reactant", "Product"), ends, strict=True):
            mev = Decimal(repr(value)).quantize(Decimal("0.001"), ROUND_HALF_UP)
            out.append(macro(f"UmaClaisen{name}EFull", f"{mev}"))
    return out


def con_frames(path: Path) -> list[tuple[float, list[tuple[float, float, float]]]]:
    """Energy and coordinates (ordered by atom id) of each image in a multi-frame .con."""
    lines = path.read_text().splitlines()
    frames = []
    i = 0
    while i + 1 < len(lines):
        if not lines[i + 1].lstrip().startswith("{"):
            i += 1
            continue
        energy = float(json.loads(lines[i + 1])["energy"])
        # Comment, header, two cell lines, two blank lines, then the component counts.
        ncomp = int(lines[i + 6].split()[0])
        counts = [int(c) for c in lines[i + 7].split()[:ncomp]]
        j = i + 9
        atoms = []
        for n in counts:
            j += 2  # element symbol and "Coordinates of Component k"
            for row in lines[j : j + n]:
                f = row.split()
                atoms.append((int(f[4]), (float(f[0]), float(f[1]), float(f[2]))))
            j += n
        frames.append((energy, [xyz for _, xyz in sorted(atoms)]))
        i = j
    return frames


def claisen_geometry_macros(paths_dir: Path) -> list[str]:
    """C2--O5 and C0--C4 at the PET-MAD SOAP Claisen climbing image.

    The saddle is the highest-energy interior image of the converged band;
    atom indices match the IRC benchmark (C2--O5 and C0--C4).
    """
    path = paths_dir / "metatomic_17_claisen_soap_lbfgs_idpp.con"
    if not path.exists():
        raise SystemExit(f"missing {path}")
    frames = con_frames(path)
    _, x = max(frames[1:-1], key=lambda f: f[0])
    return [
        macro("MetaClaisenSoapCtwoOfive", f"{math.dist(x[2], x[5]):.2f}"),
        macro("MetaClaisenSoapCzeroCfour", f"{math.dist(x[0], x[4]):.2f}"),
    ]


def rotation_macros(csv_dir: Path) -> list[str]:
    data = rows(csv_dir / "rotation_invariance_sweep.csv")
    out = []
    for skey, system in [("Hcn", "uma_01_hcn"), ("HtwoCo", "uma_03_h2co")]:
        for mkey, method in [
            ("Cart", "cartesian_cineb"),
            ("Kabsch", "cartesian_kabsch"),
            ("Soap", "soap_oas"),
            ("Morse", "morse_oas"),
        ]:
            sub = [r for r in data if r["system"] == system and r["method"] == method]
            conv = [r for r in sub if truthy(r["converged"])]
            pre = f"Rot{skey}{mkey}"
            out.append(macro(f"{pre}ConvCount", str(len(conv))))
            out.append(macro(f"{pre}Angles", str(len(sub))))
            if conv:
                calls = [int(r["force_calls"]) for r in conv]
                out.append(macro(f"{pre}CallsLo", str(min(calls))))
                out.append(macro(f"{pre}CallsHi", str(max(calls))))
                out.append(macro(f"{pre}CallsSpread", f"{max(calls) / min(calls):.1f}"))
                barriers = sorted({f"{float(r['barrier']):.3f}" for r in conv})
                out.append(macro(f"{pre}Barriers", ", ".join(barriers)))
            failed = [r["angle_deg"] for r in sub if not truthy(r["converged"])]
            out.append(
                macro(f"{pre}FailedAngles", ", ".join(failed) if failed else "none")
            )
    # H2CO OAS SOAP: the saddle reached from the aligned endpoints, the angles and
    # cost that reach it, and any other certified saddle a rotated start lands on.
    soap = [
        r for r in data if r["system"] == "uma_03_h2co" and r["method"] == "soap_oas"
    ]
    ref = next(r for r in soap if int(r["angle_deg"]) == 0)
    main_e = f"{float(ref['barrier']):.3f}"
    cert = [r for r in soap if truthy(r["converged"]) and r["saddle_index"] == "1"]
    main = [r for r in cert if f"{float(r['barrier']):.3f}" == main_e]
    alt = [r for r in cert if f"{float(r['barrier']):.3f}" != main_e]
    out.append(macro("RotHtwoCoSoapMainBarrier", main_e))
    out.append(
        macro("RotHtwoCoSoapMainCallsLo", str(min(int(r["force_calls"]) for r in main)))
    )
    out.append(
        macro("RotHtwoCoSoapMainCallsHi", str(max(int(r["force_calls"]) for r in main)))
    )
    out.append(
        macro("RotHtwoCoSoapMainAngleHi", str(max(int(r["angle_deg"]) for r in main)))
    )
    out.append(
        macro(
            "RotHtwoCoSoapAltBarrier",
            ", ".join(sorted({f"{float(r['barrier']):.3f}" for r in alt})) or "none",
        )
    )
    out.append(
        macro(
            "RotHtwoCoSoapAltAngles",
            ", ".join(r["angle_deg"] for r in alt) or "none",
        )
    )
    # Lower bound on the band energy of the failed H2CO OAS runs: truncate so
    # the quoted "still above x eV" stays true.
    stuck = [
        float(r["barrier"])
        for r in data
        if r["system"] == "uma_03_h2co"
        and r["method"] in ("soap_oas", "morse_oas")
        and not truthy(r["converged"])
    ]
    if stuck:
        out.append(macro("RotHtwoCoOasFailedMinE", str(math.floor(min(stuck)))))
    # Fewest force calls of a converged index-1 run: bounds the Poisson term
    # 1/mean of the negative binomial coefficient of variation.
    ok_calls = [
        int(r["force_calls"])
        for r in data
        if truthy(r["converged"]) and r["saddle_index"] == "1"
    ]
    if ok_calls:
        out.append(macro("RotSweepMinCalls", str(min(ok_calls))))
    return out


def irc_macros(csv_dir: Path, mlip_log: Path | None) -> list[str]:
    data = {r["saddle_source"]: r for r in rows(csv_dir / "claisen_irc_verify.csv")}
    oas = [
        data[k]
        for k in ("soap_oas_saddle", "ace_oas_saddle", "morse_oas_saddle")
        if k in data
    ]
    out = []
    # Each IRC branch is matched to the nearer endpoint; report the worse of the two matches.
    d_r = max(min(float(r["dmat_plus_to_r"]), float(r["dmat_minus_to_r"])) for r in oas)
    d_p = max(min(float(r["dmat_plus_to_p"]), float(r["dmat_minus_to_p"])) for r in oas)
    out.append(macro("ClaisenIrcOasMaxDr", f"{d_r:.3f}"))
    # Weakest (least negative) lowest curvature among the Riemannian saddles.
    out.append(
        macro("ClaisenIrcOasLam", f"{max(float(r['lambda0']) for r in oas):.1f}")
    )
    out.append(macro("ClaisenIrcOasMaxDp", f"{d_p:.3f}"))
    out.append(
        macro(
            "ClaisenIrcOasConnectCount",
            str(sum(truthy(r["connects_reactant_product"]) for r in oas)),
        )
    )
    lams = [float(r["lambda0"]) for r in oas]
    out.append(macro("ClaisenIrcOasLamLo", f"{min(lams):.2f}"))
    out.append(macro("ClaisenIrcOasLamHi", f"{max(lams):.2f}"))
    c3o5 = sorted({f"{float(r['c3_o5_ts']):.2f}" for r in oas})
    out.append(macro("ClaisenIrcOasCthreeOfive", "--".join(c3o5)))
    cart = data.get("cartesian_saddle")
    if cart is not None:
        cd_r = min(float(cart["dmat_plus_to_r"]), float(cart["dmat_minus_to_r"]))
        cd_p = min(float(cart["dmat_plus_to_p"]), float(cart["dmat_minus_to_p"]))
        # Lower bounds: truncate so the quoted "d >= x" stays true.
        out.append(macro("ClaisenIrcCartMinDr", f"{math.floor(100 * cd_r) / 100:.2f}"))
        out.append(macro("ClaisenIrcCartMinDp", f"{math.floor(100 * cd_p) / 100:.2f}"))
        out.append(
            macro(
                "ClaisenIrcCartPlateauE",
                f"{0.5 * (float(cart['e_plus_eV']) + float(cart['e_minus_eV'])):.2f}",
            )
        )
        out.append(
            macro(
                "ClaisenIrcCartJoinsEnds",
                "Yes" if truthy(cart["connects_reactant_product"]) else "No",
            )
        )
        out.append(macro("ClaisenIrcCartCthreeOfive", f"{float(cart['c3_o5_ts']):.2f}"))
        out.append(macro("ClaisenIrcCartTsMaxF", f"{float(cart['ts_max_force']):.3f}"))
        span = max(
            abs(float(cart["e_plus_eV"]) - float(cart["e_ts_eV"])),
            abs(float(cart["e_minus_eV"]) - float(cart["e_ts_eV"])),
        )
        out.append(macro("ClaisenIrcCartBranchSpanMeV", f"{math.ceil(1000 * span):d}"))
    ends = claisen_endpoint_energies(mlip_log)
    if ends is not None:
        out.append(macro("UmaClaisenReactantE", f"{ends[0]:.2f}"))
        out.append(macro("UmaClaisenProductE", f"{ends[1]:.2f}"))
    return out


# Final energies within this many meV count as the same minimum.
RGMIN_SAME_MIN_MEV = 5.0


def rgmin_macros(csv_dir: Path) -> list[str]:
    data = rows(csv_dir / "rgmin_descriptor_relax.csv")
    by = {}
    for r in data:
        by.setdefault(r["solver"], []).append(r)
    eucl_tot = sum(int(r["evals"]) for r in by["lbfgs_euclidean"])
    out = []
    for skey, solver in [
        ("MorseManifold", "rlbfgs_morse_manifold"),
        ("MorsePrecon", "lbfgs_morse_precon"),
        ("SoapManifold", "rlbfgs_soap_manifold"),
        ("SoapPrecon", "lbfgs_soap_precon"),
        ("Rigid", "rlbfgs_rigid"),
        ("Lindh", "lbfgs_lindh"),
    ]:
        tot = sum(int(r["evals"]) for r in by[solver])
        out.append(
            macro(f"Rgmin{skey}CutPct", f"{100.0 * (eucl_tot - tot) / eucl_tot:.0f}")
        )
        out.append(
            macro(f"Rgmin{skey}ExtraPct", f"{100.0 * (tot - eucl_tot) / eucl_tot:.0f}")
        )
        med = statistics.median(int(r["evals"]) for r in by[solver])
        out.append(macro(f"Rgmin{skey}MedEvalsExact", f"{med:g}"))
    # Total-evaluation table cells; the cheapest solver (ties included) is bold.
    totals = {
        skey: sum(int(r["evals"]) for r in by[solver])
        for skey, solver in [
            ("Eucl", "lbfgs_euclidean"),
            ("Lindh", "lbfgs_lindh"),
            ("Rigid", "rlbfgs_rigid"),
            ("SoapPrecon", "lbfgs_soap_precon"),
            ("MorsePrecon", "lbfgs_morse_precon"),
            ("SoapManifold", "rlbfgs_soap_manifold"),
            ("MorseManifold", "rlbfgs_morse_manifold"),
        ]
    }
    best = min(totals.values())
    for skey, tot in totals.items():
        out.append(macro(f"Rgmin{skey}TotCell", bold_text(str(tot), tot == best)))
    out.append(macro("RgminEuclTotEvalsExact", str(eucl_tot)))
    out.append(macro("RgminRunsTotal", str(len(data))))
    out.append(macro("RgminSolversTotal", str(len(by))))

    # Each manifold solver against Euclidean L-BFGS on the tasks both converge.
    # Two runs end in the same minimum when their final energies agree within
    # RGMIN_SAME_MIN_MEV; otherwise the manifold run left the Euclidean basin
    # and ends lower or higher. Nothing here presumes which solver is cheaper
    # or how many runs change basin.
    eucl = {
        (r["backend"], r["system"]): r
        for r in by["lbfgs_euclidean"]
        if truthy(r["converged"])
    }
    names = {"uma": "UMA", "metatomic": "PET-MAD"}

    def task_tex(key: tuple[str, str]) -> str:
        return f"{names.get(key[0], key[0])} {TASK_TEX[key[1]]}"

    out.append(macro("RgminSameMinTolMeV", f"{RGMIN_SAME_MIN_MEV:g}"))
    for stem, solver in [
        ("Soap", "rlbfgs_soap_manifold"),
        ("Morse", "rlbfgs_morse_manifold"),
    ]:
        pre = f"Rgmin{stem}"
        paired = []
        for r in by[solver]:
            key = (r["backend"], r["system"])
            if truthy(r["converged"]) and key in eucl:
                e = eucl[key]
                dmev = 1000.0 * (float(r["final_energy"]) - float(e["final_energy"]))
                paired.append((dmev, key, int(r["evals"]), int(e["evals"])))
        paired.sort()
        same = [t for t in paired if abs(t[0]) <= RGMIN_SAME_MIN_MEV]
        lower = [t for t in paired if t[0] < -RGMIN_SAME_MIN_MEV]
        higher = [t for t in paired if t[0] > RGMIN_SAME_MIN_MEV]
        mine = sum(t[2] for t in same)
        ref = sum(t[3] for t in same)
        out.append(macro(f"{pre}PairedTasks", str(len(paired))))
        out.append(macro(f"{pre}SameMinTasks", str(len(same))))
        out.append(macro(f"{pre}SameMinWins", str(sum(t[2] < t[3] for t in same))))
        out.append(macro(f"{pre}SameMinTies", str(sum(t[2] == t[3] for t in same))))
        out.append(macro(f"{pre}SameMinLosses", str(sum(t[2] > t[3] for t in same))))
        out.append(macro(f"{pre}SameMinEvals", str(mine)))
        out.append(macro(f"{pre}SameMinEuclEvals", str(ref)))
        if ref:
            out.append(macro(f"{pre}SameMinEvalsRatio", f"{mine / ref:.2f}"))
            out.append(
                macro(f"{pre}SameMinEvalsPct", f"{100.0 * (mine - ref) / ref:+.0f}")
            )
        out.append(macro(f"{pre}OtherMinTasks", str(len(lower) + len(higher))))
        out.append(macro(f"{pre}LowerMinTasks", str(len(lower))))
        out.append(macro(f"{pre}HigherMinTasks", str(len(higher))))
        for word, group in (("Lower", lower), ("Higher", higher)):
            out.append(
                macro(
                    f"{pre}{word}MinList",
                    ", ".join(
                        f"{task_tex(key)} (${dmev:+.1f}$\\,meV)"
                        for dmev, key, _, _ in group
                    )
                    or "none",
                )
            )
        # One lettered pair of macros per run that ends lower, deepest first.
        if len(lower) > len(LETTERS):
            raise SystemExit(f"more than {len(LETTERS)} lower minima for {solver}")
        for i, (dmev, key, mine_i, ref_i) in enumerate(lower):
            out.append(macro(f"{pre}Deeper{LETTERS[i]}MeV", f"{dmev:.1f}"))
            out.append(macro(f"{pre}Deeper{LETTERS[i]}Task", task_tex(key)))
            out.append(macro(f"{pre}Deeper{LETTERS[i]}Evals", str(mine_i)))
            out.append(macro(f"{pre}Deeper{LETTERS[i]}EuclEvals", str(ref_i)))
        if stem == "Soap":
            # Euclidean cost on the SOAP same-minimum tasks, under its first name.
            out.append(macro("RgminEuclSameMinEvals", str(ref)))
    return out


def sylvester_macros(csv_dir: Path) -> list[str]:
    """Positive-subspace Hessian conditioning on the four UMA saddles (Sylvester check).

    KEucl is kappa_+(H_E), KRiem is kappa_+ of the metric-whitened Hessian and Ratio
    is their quotient as written by the benchmark. RatioCell is bold where the
    metric compresses the spectrum (ratio above one); SylRatioMin/Max span those.
    """
    data = {r["system"]: r for r in rows(csv_dir / "sylvester_minmode_verify.csv")}
    out = []
    compress = []
    for key, system in [
        ("HtwoCo", "uma_03_h2co"),
        ("Vinyl", "uma_14_vinyl_alcohol"),
        ("Da", "uma_09_parentdielsalder"),
        ("Claisen", "uma_17_claisen"),
    ]:
        if system not in data:
            raise SystemExit(f"no sylvester_minmode_verify row for {system}")
        r = data[system]
        ratio = float(r["cond_ratio"])
        hvp_e = int(r["hvp_eucl"])
        hvp_r = int(r["hvp_riem"])
        out.append(macro(f"Syl{key}KEucl", f"{float(r['kappa_pos_eucl']):.2f}"))
        out.append(macro(f"Syl{key}KRiem", f"{float(r['kappa_pos_riem']):.2f}"))
        out.append(macro(f"Syl{key}Ratio", f"{ratio:.2f}"))
        out.append(
            macro(f"Syl{key}RatioCell", bold_text(f"{ratio:.2f}$\\times$", ratio > 1.0))
        )
        out.append(macro(f"Syl{key}HvpEucl", str(hvp_e)))
        out.append(macro(f"Syl{key}HvpRiem", str(hvp_r)))
        out.append(macro(f"Syl{key}HvpRatio", f"{hvp_r / hvp_e:.1f}"))
        if ratio > 1.0:
            compress.append(ratio)
    out.append(macro("SylRatioMin", f"{min(compress):.1f}"))
    out.append(macro("SylRatioMax", f"{max(compress):.1f}"))
    return out


def neb_macros(csv_dir: Path) -> list[str]:
    """Model-surface CI-NEB outcomes (HCN, Wales LJ7, Cu(100)) for the prose."""
    data = rows(csv_dir / "neb_comparison.csv")
    cases = [
        # (macro stem, system, method, descriptor, init_kind)
        ("HcnCart", "hcn", "cartesian_cineb", "none", "arc"),
        ("HcnSoap", "hcn", "descriptor_cineb", "soap", "arc"),
        ("LjZeroCart", "lj7_clean", "cartesian_cineb", "none", "linear"),
        ("LjZeroSoap", "lj7_clean", "descriptor_cineb", "soap", "linear"),
        ("LjZeroSoapMean", "lj7_clean", "descriptor_cineb", "soap_mean", "linear"),
        ("LjZeroAce", "lj7_clean", "descriptor_cineb", "ace", "linear"),
        ("LjZeroMorse", "lj7_clean", "descriptor_cineb", "morse_pair", "linear"),
        ("LjFifteenCart", "lj7_rot15", "cartesian_cineb", "none", "linear"),
        ("LjFifteenKabsch", "lj7_rot15", "cartesian_kabsch", "none", "linear"),
        ("LjFifteenSoap", "lj7_rot15", "descriptor_cineb", "soap", "linear"),
        ("LjFifteenAce", "lj7_rot15", "descriptor_cineb", "ace", "linear"),
        ("LjFifteenMorse", "lj7_rot15", "descriptor_cineb", "morse_pair", "linear"),
        ("LjFortyFiveCart", "lj7_rot45", "cartesian_cineb", "none", "linear"),
        ("LjFortyFiveKabsch", "lj7_rot45", "cartesian_kabsch", "none", "linear"),
        ("LjFortyFiveSoap", "lj7_rot45", "descriptor_cineb", "soap", "linear"),
        ("LjFortyFiveAce", "lj7_rot45", "descriptor_cineb", "ace", "linear"),
        ("LjFortyFiveMorse", "lj7_rot45", "descriptor_cineb", "morse_pair", "linear"),
        ("CuCart", "cu100_hop", "cartesian_cineb", "none", "linear"),
        ("CuSoap", "cu100_hop", "descriptor_cineb", "soap", "linear"),
        ("CuMorse", "cu100_hop", "descriptor_cineb", "morse_pair", "linear"),
    ]
    out = []
    picked = {}
    for stem, system, method, desc, init in cases:
        hits = [
            r
            for r in data
            if (r["system"], r["method"], r["descriptor"], r["init_kind"])
            == (system, method, desc, init)
        ]
        if not hits:
            raise SystemExit(f"no neb_comparison row for {stem}")
        # Several rows share a key (projection or spring ablations); the first is the default arm.
        r = hits[0]
        picked[stem] = r
        cert = truthy(r["converged"]) and r["saddle_index"] == "1"
        out.append(macro(f"Neb{stem}Calls", r["force_calls"]))
        out.append(macro(f"Neb{stem}Certified", "Yes" if cert else "No"))
    out.append(macro("NebHcnBarrier", f"{float(picked['HcnCart']['barrier']):.4f}"))
    out.append(macro("NebHcnLam", f"{float(picked['HcnCart']['lambda0']):.2f}"))
    out.append(macro("NebCuSoapBarrier", f"{float(picked['CuSoap']['barrier']):.3f}"))
    hcn_cart = next(
        r
        for r in data
        if (r["system"], r["descriptor"], r["init_kind"]) == ("hcn", "none", "arc")
    )
    hcn_soap = next(
        r
        for r in data
        if (r["system"], r["descriptor"], r["init_kind"]) == ("hcn", "soap", "arc")
    )
    ratio = int(hcn_cart["force_calls"]) / int(hcn_soap["force_calls"])
    out.append(macro("NebHcnSoapCutRatio", f"{ratio:.1f}"))
    # LJ7 from linear paths: the endpoint rotations at which a chart misses the
    # force tolerance, and the barrier range of the certified index-1 saddles.
    lj_angle = {"lj7_clean": "0", "lj7_rot15": "15", "lj7_rot45": "45"}
    lj = [r for r in data if r["system"] in lj_angle]
    for dkey, desc in (("Ace", "ace"), ("Morse", "morse_pair")):
        failed = [
            lj_angle[r["system"]]
            for r in lj
            if (r["method"], r["descriptor"], r["init_kind"])
            == ("descriptor_cineb", desc, "linear")
            and not truthy(r["converged"])
        ]
        out.append(macro(f"NebLj{dkey}FailedAngles", ", ".join(failed) or "none"))
    lj_barriers = [
        float(r["barrier"])
        for r in lj
        if truthy(r["converged"]) and r["saddle_index"] == "1"
    ]
    out.append(macro("NebLjBarrierMin", f"{min(lj_barriers):.2f}"))
    out.append(macro("NebLjBarrierMax", f"{max(lj_barriers):.2f}"))
    return out


def xtb_macros(csv_dir: Path) -> list[str]:
    """GFN2-xTB CI-NEB ratios quoted in the prose (first row per key is the default arm)."""
    data = rows(csv_dir / "xtb_neb.csv")

    def first(system: str, method: str, desc: str) -> dict[str, str]:
        return next(
            r
            for r in data
            if (r["system"], r["method"], r["descriptor"]) == (system, method, desc)
        )

    names = {"soap": "SOAP", "ace": "ACE", "morse_pair": "Morse-pair"}
    out = []
    riem = [r for r in data if r["method"] == "descriptor_cineb"]
    cert = [r for r in riem if truthy(r["converged"]) and r["saddle_index"] == "1"]
    out.append(macro("XtbRiemCertified", str(len(cert))))
    out.append(macro("XtbRiemAll", str(len(riem))))
    cart = first("xtb_hcn", "cartesian_cineb", "none")
    morse = first("xtb_hcn", "descriptor_cineb", "morse_pair")
    out.append(
        macro("XtbHcnCartConverged", "Yes" if truthy(cart["converged"]) else "No")
    )
    out.append(macro("XtbHcnCartCallsRaw", cart["force_calls"]))
    out.append(
        macro(
            "XtbHcnMorseCutRatio",
            f"{int(cart['force_calls']) / int(morse['force_calls']):.1f}",
        )
    )
    rot_cart = int(first("xtb_hcn_rot30", "cartesian_cineb", "none")["force_calls"])
    best = min(
        (first("xtb_hcn_rot30", "descriptor_cineb", d) for d in names),
        key=lambda r: int(r["force_calls"]),
    )
    out.append(macro("XtbHcnRotBestDesc", names[best["descriptor"]]))
    out.append(
        macro("XtbHcnRotBestCutRatio", f"{rot_cart / int(best['force_calls']):.1f}")
    )
    vin_cart = int(
        first("xtb_vinyl_alcohol_rot30", "cartesian_cineb", "none")["force_calls"]
    )
    vin_soap = int(
        first("xtb_vinyl_alcohol_rot30", "descriptor_cineb", "soap")["force_calls"]
    )
    out.append(macro("XtbVinylRotSoapCutRatio", f"{vin_cart / vin_soap:.2f}"))
    # Kabsch-aligned failed counts and IDPP/table totals (eliminates raw literals in edtab:xtb)
    out.append(
        macro(
            "XtbHcnRotKabschCalls",
            first("xtb_hcn_rot30", "cartesian_kabsch", "none")["force_calls"],
        )
    )
    out.append(
        macro(
            "XtbVinylRotKabschCalls",
            first("xtb_vinyl_alcohol_rot30", "cartesian_kabsch", "none")["force_calls"],
        )
    )
    idpp_cart = next(
        r
        for r in data
        if (r["system"], r["method"], r["init_kind"])
        == ("xtb_vinyl_alcohol", "cartesian_cineb", "idpp")
    )
    idpp_soap = next(
        r
        for r in data
        if (r["system"], r["method"], r["init_kind"])
        == ("xtb_vinyl_alcohol", "descriptor_cineb", "idpp")
    )
    out.append(macro("XtbVinylIdppCartCalls", idpp_cart["force_calls"]))
    out.append(macro("XtbVinylIdppSoapCalls", idpp_soap["force_calls"]))
    conv_all = sum(truthy(r["converged"]) for r in data)
    out.append(macro("XtbTotalConvCount", str(conv_all)))
    out.append(macro("XtbTotalRunCount", str(len(data))))
    # Barriers on the SOAP paths drawn in the xTB MEP figure (two decimals).
    for stem, system in [("Hcn", "xtb_hcn"), ("Vinyl", "xtb_vinyl_alcohol")]:
        r = first(system, "descriptor_cineb", "soap")
        out.append(macro(f"Xtb{stem}MepBarrier", f"{float(r['barrier']):.2f}"))
    return out


def multisaddle_macros(csv_dir: Path) -> list[str]:
    """LJ7 single-ended Lanczos escape rates and cost per unique mechanism."""
    data = rows(csv_dir / "multisaddle_lj7_akmc.csv")
    stems = {
        "cartesian_random": "Cart",
        "cartesian_deflated": "CartDefl",
        "riemannian_g_inv": "Riem",
        "riemannian_deflated": "Defl",
    }
    out = []
    totals = {}
    for policy, stem in stems.items():
        runs = [r for r in data if r["policy"] == policy]
        if not runs:
            continue
        hits = sum(truthy(r["is_index1"]) for r in runs)
        calls = sum(int(r["force_calls"]) for r in runs)
        unique = max(int(r["cum_unique_mechanisms"]) for r in runs)
        totals[stem] = calls
        out.append(macro(f"Ms{stem}HitPct", f"{100.0 * hits / len(runs):.0f}"))
        out.append(macro(f"Ms{stem}CallsPerUnique", f"{calls / unique:,.0f}"))
    cut = 100.0 * (totals["Cart"] - totals["Defl"]) / totals["Cart"]
    out.append(macro("MsDeflCallsCutPct", f"{cut:.1f}"))
    if "CartDefl" in totals:
        cd_cut = 100.0 * (totals["Cart"] - totals["CartDefl"]) / totals["Cart"]
        out.append(macro("MsCartDeflCallsCutPct", f"{cd_cut:.1f}"))
    return out


def dimer_budgets(bench_src: Path) -> tuple[int, int]:
    """Iteration budgets of the LJ7 searches, read from the harness source.

    Returns the metric dimer's budget (the default of RGDESC_MDIMER_ITERS) and
    the Euclidean dimer's (the literal passed to its session). The records do
    not carry either number, so a stage run with RGDESC_MDIMER_ITERS set in
    its environment is not described by these.
    """
    if not bench_src.is_file():
        raise SystemExit(f"missing harness source {bench_src} (--bench-src)")
    src = bench_src.read_text()
    metric = re.findall(
        r'env::var\("RGDESC_MDIMER_ITERS"\)(?:(?!;).)*?\.unwrap_or\((\d+)\)', src, re.S
    )
    eucl = set(re.findall(r"sess\.run\(&counter,\s*(\d+)\)", src))
    if len(metric) != 1 or len(eucl) != 1:
        raise SystemExit(
            f"cannot read the dimer budgets from {bench_src}: "
            f"metric {metric}, Euclidean {sorted(eucl)}"
        )
    return int(metric[0]), int(eucl.pop())


def multisaddle_seed_macros(csv_dir: Path, bench_src: Path) -> list[str]:
    """LJ7 ablation over seeds: per-seed means, and paired differences against
    Cartesian random launches.

    Every policy gets the same macros. A difference is policy minus Cartesian
    random with its sign; DiffSe is the standard error of the paired
    differences. HitWins and UniqueWins count seeds where the policy finds
    more than Cartesian random, Losses seeds where it finds fewer; CallsFewer
    and CallsMore count seeds by force calls spent. No name presumes which
    way a policy falls.
    """
    path = csv_dir / "multisaddle_lj7_seeds.csv"
    if not path.exists():
        return []
    data = rows(path)
    stems = {
        "cartesian_random": "Cart",
        "cartesian_deflated": "CartDefl",
        "cartesian_kabsch_deflated": "Kabsch",
        "riemannian_g_inv": "Riem",
        "riemannian_deflated": "Defl",
        "metric_dimer": "Mdim",
        "metric_dimer_deflated": "MdimDefl",
    }
    unknown = sorted({r["policy"] for r in data} - set(stems))
    if unknown:
        raise SystemExit(
            f"multisaddle_lj7_seeds.csv has policies without macros: {unknown}"
        )
    per: dict[tuple[str, str], dict[str, float]] = {}
    for r in data:
        rec = per.setdefault(
            (r["seed"], r["policy"]),
            {"hits": 0, "calls": 0, "unique": 0, "launches": 0},
        )
        rec["hits"] += truthy(r["is_index1"])
        rec["calls"] = max(rec["calls"], int(r["cum_force_calls"]))
        rec["unique"] = max(rec["unique"], int(r["cum_unique_mechanisms"]))
        rec["launches"] += 1
    seeds = sorted({k[0] for k in per})
    n = len(seeds)
    launches = {int(rec["launches"]) for rec in per.values()}
    if len(launches) != 1:
        raise SystemExit(f"launch counts differ between seeds or policies: {launches}")
    out = [
        macro("MsSeedCount", str(n)),
        macro("MsSeedLaunches", str(launches.pop())),
        macro("MsSeedPolicies", str(len({k[1] for k in per}))),
    ]

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs)

    mdim_iters, eucl_iters = dimer_budgets(bench_src)
    out.append(macro("MsSeedMdimIters", str(mdim_iters)))
    out.append(macro("MsSeedEuclIters", str(eucl_iters)))
    for policy, stem in stems.items():
        if any((s, policy) not in per for s in seeds):
            continue
        recs = [per[(s, policy)] for s in seeds]
        hits = sum(r["hits"] for r in recs)
        calls = sum(r["calls"] for r in recs)
        out.append(macro(f"MsSeed{stem}Hits", f"{hits / n:.1f}"))
        out.append(
            macro(f"MsSeed{stem}Unique", f"{mean([r['unique'] for r in recs]):.1f}")
        )
        out.append(macro(f"MsSeed{stem}Calls", f"{calls / n:,.0f}"))
        out.append(
            macro(
                f"MsSeed{stem}HitPct",
                f"{100.0 * hits / sum(r['launches'] for r in recs):.0f}",
            )
        )
        out.append(
            macro(f"MsSeed{stem}SeedsWithHit", str(sum(r["hits"] > 0 for r in recs)))
        )
        if hits:
            out.append(macro(f"MsSeed{stem}CallsPerHit", f"{calls / hits:,.0f}"))
        if policy == "cartesian_random":
            continue
        ref_calls = sum(per[(s, "cartesian_random")]["calls"] for s in seeds)
        out.append(
            macro(
                f"MsSeed{stem}CallsPct",
                f"{100.0 * (calls - ref_calls) / ref_calls:+.0f}",
            )
        )
        for key, label in (("hits", "Hit"), ("unique", "Unique"), ("calls", "Calls")):
            d = [
                per[(s, policy)][key] - per[(s, "cartesian_random")][key] for s in seeds
            ]
            m = mean(d)
            se = (sum((x - m) ** 2 for x in d) / (n - 1)) ** 0.5 / n**0.5
            more, fewer = sum(x > 0 for x in d), sum(x < 0 for x in d)
            if key == "calls":
                out.append(macro(f"MsSeed{stem}CallsDiff", f"{m:+,.0f}"))
                out.append(macro(f"MsSeed{stem}CallsDiffSe", f"{se:,.0f}"))
                out.append(macro(f"MsSeed{stem}CallsFewer", str(fewer)))
                out.append(macro(f"MsSeed{stem}CallsMore", str(more)))
                continue
            out.append(macro(f"MsSeed{stem}{label}Diff", f"{m:+.1f}"))
            out.append(macro(f"MsSeed{stem}{label}DiffSe", f"{se:.1f}"))
            out.append(macro(f"MsSeed{stem}{label}Wins", str(more)))
            out.append(macro(f"MsSeed{stem}{label}Losses", str(fewer)))
    return out


def spectral_cutoff_macros(csv_dir: Path) -> list[str]:
    """Pullback and spectral kernels on the rank-deficient pair-cutoff chart."""
    path = csv_dir / "spectral_kernel_cutoff.csv"
    if not path.exists():
        return []
    data = rows(path)
    sys_stem = {"uma_17_claisen": "Cl", "uma_09_parentdielsalder": "Da"}
    var_stem = {
        "matern52_pullback_raw": "FiveRaw",
        "matern52_spectral": "FiveSpec",
        "matern72_pullback_raw": "SevenRaw",
        "matern72_spectral": "SevenSpec",
    }
    out = [macro("CutPairCutoff", f"{float(data[0]['pair_cutoff']):.1f}")]
    seen = set()
    for r in data:
        ss, vs = sys_stem[r["system"]], var_stem[r["variant"]]
        if ss not in seen:
            seen.add(ss)
            out.append(macro(f"Cut{ss}Rank", r["min_jac_rank"]))
            out.append(macro(f"Cut{ss}Horiz", r["horizontal_dim"]))
            out.append(
                macro(f"Cut{ss}KerPct", f"{100.0 * float(r['force_ker_frac']):.0f}")
            )
        out.append(macro(f"Cut{ss}{vs}E", f"{float(r['loo_e_mae_meV']):.1f}"))
        out.append(macro(f"Cut{ss}{vs}F", f"{float(r['loo_f_mae_eV_A']):.3f}"))
        out.append(macro(f"Cut{ss}{vs}Nlml", f"{float(r['nlml']):,.1f}"))
        if vs.endswith("Spec"):
            ratio = float(r["residual_sf2"]) / float(r["residual_sf2_floor"])
            out.append(macro(f"Cut{ss}{vs}FloorRatio", f"{ratio:.1f}"))
            # Fitted variances of the pullback signal and of the Cartesian
            # residual: their ratio says which term carries the model.
            out.append(macro(f"Cut{ss}{vs}SigF", sci(float(r["sf2"]))))
            out.append(macro(f"Cut{ss}{vs}SigPerp", f"{float(r['residual_sf2']):.2f}"))
        # Hyperparameters the optimizer left on a bound, as math for the text.
        names = [b for b in re.split(r"[;|, ]+", r.get("at_bound", "")) if b]
        out.append(
            macro(
                f"Cut{ss}{vs}AtBound",
                ", ".join(f"\\({BOUND_SYMBOL.get(b, b)}\\)" for b in names) or "none",
            )
        )
    ok = sum(r.get("opt_success", "").strip().lower() == "true" for r in data)
    out.append(macro("CutFitsConverged", str(ok)))
    out.append(macro("CutFits", str(len(data))))
    return out


BOUND_SYMBOL = {
    "sf2": r"\sigma_f^2",
    "ell": r"\ell",
    "residual_sf2": r"\sigma_{\perp}^2",
    "residual_ell": r"\ell_{\perp}",
}


OCI_BACKENDS = [("Uma", "uma_"), ("Pet", "metatomic_"), ("", "")]
OCI_CHARTS = [("Soap", "soap"), ("Ace", "ace"), ("Morse", "morse_pair")]
# (macro stem, method): the Cartesian run, each chart handing off to a
# Euclidean climbing-image search, and each chart climbing in its own metric.
OCI_ARMS = (
    [("Cart", "cartesian_ocineb")]
    + [(stem, f"riemannian_{d}_ocineb") for stem, d in OCI_CHARTS]
    + [(f"{stem}Metric", f"riemannian_{d}_metric_ocineb") for stem, d in OCI_CHARTS]
)
# Two certified runs are on the same saddle when their barriers agree within
# this tolerance (eV), the tolerance of the hierarchical models.
SAME_SADDLE_TOL_EV = 0.05


def certified(r: dict[str, str]) -> bool:
    return truthy(r["converged"]) and r["saddle_index"] == "1"


def paired_calls(
    pairs: list[tuple[dict[str, str], dict[str, str]]], stem: str
) -> list[str]:
    """Raw paired comparison of force calls, arm against reference.

    A pair counts when both runs certify an index-1 saddle and their barriers
    agree within SAME_SADDLE_TOL_EV. Pairs is that count, CallsRatio the
    quotient of the summed calls (arm over reference), Fewer and More the
    pairs where the arm spends fewer or more calls.
    """
    ok = [
        (int(a["force_calls"]), int(b["force_calls"]))
        for a, b in pairs
        if certified(a)
        and certified(b)
        and abs(float(a["barrier"]) - float(b["barrier"])) <= SAME_SADDLE_TOL_EV
    ]
    out = [macro(f"{stem}Pairs", str(len(ok)))]
    if ok:
        arm, ref = sum(x for x, _ in ok), sum(y for _, y in ok)
        out.append(macro(f"{stem}ArmCalls", f"{arm:,}"))
        out.append(macro(f"{stem}RefCalls", f"{ref:,}"))
        out.append(macro(f"{stem}CallsRatio", f"{arm / ref:.2f}"))
        out.append(macro(f"{stem}Fewer", str(sum(x < y for x, y in ok))))
        out.append(macro(f"{stem}More", str(sum(x > y for x, y in ok))))
    return out


def ocineb_macros(csv_dir: Path) -> list[str]:
    """OCI-NEB outcomes per arm and potential, raw paired call ratios of the
    metric arms, and the Claisen outcome of each arm.

    Conv counts runs within the force tolerance, Cert those that also verify
    index one, Calls sums force calls over every run of the arm. The stem
    without a potential pools UMA and PET-MAD.
    """
    data = rows(csv_dir / "mlip_ocineb.csv")
    by = {(r["system"], r["method"]): r for r in data}
    if len(by) != len(data):
        raise SystemExit("mlip_ocineb.csv repeats a (system, method) row")
    arms = [(stem, m) for stem, m in OCI_ARMS if any(r["method"] == m for r in data)]
    unknown = sorted({r["method"] for r in data} - {m for _, m in OCI_ARMS})
    if unknown:
        raise SystemExit(f"mlip_ocineb.csv has arms without macros: {unknown}")
    out = [macro("OcinebArms", str(len(arms)))]
    out.append(macro("OcinebSystems", str(len({r["system"] for r in data}))))
    for bkey, prefix in OCI_BACKENDS:
        for stem, method in arms:
            runs = [
                r
                for r in data
                if r["method"] == method and r["system"].startswith(prefix)
            ]
            pre = f"Ocineb{bkey}{stem}"
            out.append(
                macro(f"{pre}Conv", str(sum(truthy(r["converged"]) for r in runs)))
            )
            out.append(macro(f"{pre}Cert", str(sum(certified(r) for r in runs))))
            out.append(macro(f"{pre}Total", str(len(runs))))
            out.append(
                macro(f"{pre}Calls", f"{sum(int(r['force_calls']) for r in runs):,}")
            )
    # Metric OCI-NEB against Cartesian OCI-NEB, against the same chart handing
    # off to a Euclidean climb, and against the same chart's CI-NEB band.
    cineb = {
        (r["system"], r["descriptor"]): r
        for r in rows(csv_dir / "mlip_neb.csv")
        if r["method"] == "descriptor_cineb"
    }
    for bkey, prefix in OCI_BACKENDS:
        systems = sorted({r["system"] for r in data if r["system"].startswith(prefix)})
        for stem, desc in OCI_CHARTS:
            method = f"riemannian_{desc}_metric_ocineb"
            mine = [(s, by[s, method]) for s in systems if (s, method) in by]
            if not mine:
                continue
            pre = f"Ocineb{bkey}{stem}Metric"
            for ref_stem, ref in [
                ("VsCart", lambda s: by.get((s, "cartesian_ocineb"))),
                ("VsHandoff", lambda s, d=desc: by.get((s, f"riemannian_{d}_ocineb"))),
                ("VsCi", lambda s, d=desc: cineb.get((s, d))),
            ]:
                pairs = [(r, ref(s)) for s, r in mine if ref(s) is not None]
                out += paired_calls(pairs, f"{pre}{ref_stem}")
    claisen = {r["method"]: r for r in data if r["system"] == "uma_17_claisen"}
    for stem, method in arms:
        r = claisen[method]
        cert = certified(r)
        out.append(macro(f"OcClaisen{stem}Certified", "Yes" if cert else "No"))
        out.append(macro(f"OcClaisen{stem}Calls", r["force_calls"]))
        out.append(macro(f"OcClaisen{stem}Handoff", r["handoff_step"]))
        out.append(macro(f"OcClaisen{stem}Barrier", f"{float(r['barrier']):.3f}"))
        if cert:
            out.append(macro(f"OcClaisen{stem}Lam", f"{float(r['lambda0']):.3f}"))
    return out


GPR_SI_NAMES = {
    "01_hcn": "01 HCN",
    "02_hcch": "02 HCCH",
    "03_h2co": r"03 $\mathrm{H_2CO}$",
    "04_ch3o": r"04 $\mathrm{CH_3O}$",
    "05_cyclopropyl": "05 Cyclopropyl",
    "06_bicyclobutane": "06 Bicyclobutane",
    "08_formyloxyethyl": "08 Formyloxyethyl",
    "09_parentdielsalder": "09 Diels--Alder",
    "10_tetrazine": "10 Tetrazine",
    "11_trans_butadiene": "11 Trans-butadiene",
    "12_ethane_h2_abstraction": r"12 Ethane $\mathrm{H_2}$ abst.",
    "13_hf_abstraction": "13 HF abstraction",
    "14_vinyl_alcohol": "14 Vinyl alcohol",
    "15_hocl": "15 HOCl",
    "16_h2po4_anion": r"16 $\mathrm{H_2PO_4^-}$",
    "17_claisen": "17 Claisen",
    "18_silylene_insertion": "18 Silylene ins.",
    "19_hnccs": "19 HNCCS",
    "20_hconh3_cation": r"20 $\mathrm{HCONH_3^+}$",
    "21_acrolein_rot": "21 Acrolein rot.",
    "22_hconhoh": "22 HCONHOH",
    "23_hcn_h2": r"23 $\mathrm{HCN+H_2}$",
    "24_h2cnh": r"24 $\mathrm{H_2CNH}$",
    "25_hcnh2": r"25 $\mathrm{HCNH_2}$",
}


def gpridge_si_table_macros(csv_dir: Path) -> list[str]:
    """Rows of the SI paired GPRidge table, so no cell is typed by hand.

    The lowest evaluation count per reaction is bold (ties all bold). The
    SE cell of a reaction whose SE barrier differs from pairwise by more
    than the largest three-arm spread among the other reactions carries a
    dagger: that arm stopped on a different stationary point.
    """
    path = csv_dir / "gpridge_descriptors_all_uma.csv"
    if not path.exists():
        return []
    arms = ("vanilla_pair", "rgdesc_soap_resid", "rgdesc_soap_matern52")
    by = {}
    for r in rows(path):
        by.setdefault(r["label"], {})[r["arm"]] = r
    keys = sorted(
        k
        for k, v in by.items()
        if all(a in v and truthy(v[a]["converged"]) for a in arms)
    )

    def calls(k: str, a: str) -> int:
        return int(by[k][a]["oracle_calls"])

    def eb(k: str, a: str) -> float:
        return float(by[k][a]["barrier_eV"])

    spreads = sorted(
        max(eb(k, a) for a in arms) - min(eb(k, a) for a in arms) for k in keys
    )
    tol = spreads[-2] if len(spreads) > 1 else float("inf")

    def signed(d: int) -> str:
        return "0" if d == 0 else f"${d:+d}$"

    body = []
    sums = dict.fromkeys(("p", "s", "m"), 0)
    walls = {"p": 0.0, "m": 0.0}
    hard = dict.fromkeys(("p", "s", "m"), 0)
    hwalls = {"p": 0.0, "m": 0.0}
    nhard = 0
    for k in keys:
        c = {"p": calls(k, arms[0]), "s": calls(k, arms[1]), "m": calls(k, arms[2])}
        best = min(c.values())
        cell = {x: (rf"\textbf{{{v}}}" if v == best else str(v)) for x, v in c.items()}
        if abs(eb(k, arms[1]) - eb(k, arms[0])) > tol:
            cell["s"] += r"$^{\dagger}$"
        tp = float(by[k][arms[0]]["wall_s"])
        tm = float(by[k][arms[2]]["wall_s"])
        body.append(
            f"{GPR_SI_NAMES.get(k, k.replace('_', ' '))} & {cell['p']} & {cell['s']} & "
            f"{cell['m']} & {signed(c['s'] - c['p'])} & {signed(c['m'] - c['p'])} & "
            f"{tp:.1f} & {tm:.1f} & {eb(k, arms[0]):.3f} \\\\"
        )
        for x in sums:
            sums[x] += c[x]
        walls["p"] += tp
        walls["m"] += tm
        if c["p"] >= 30:
            nhard += 1
            for x in hard:
                hard[x] += c[x]
            hwalls["p"] += tp
            hwalls["m"] += tm

    def total(label: str, t: dict, w: dict) -> str:
        best = min(t.values())
        cell = {x: (rf"\textbf{{{v}}}" if v == best else str(v)) for x, v in t.items()}
        return (
            rf"\textbf{{{label}}} & {cell['p']} & {cell['s']} & {cell['m']} & "
            f"{signed(t['s'] - t['p'])} & {signed(t['m'] - t['p'])} & "
            rf"{w['p']:.1f} & {w['m']:.1f} & --- \\"
        )

    return [
        macro("GprSiRows", "\n".join(body)),
        macro("GprSiSumRow", total(f"Sum ({len(keys)} conv.)", sums, walls)),
        macro(
            "GprSiHardRow",
            total(rf"Hard ($\ge 30$ pair, $n={nhard}$)", hard, hwalls),
        ),
        macro("GprSiConvCount", str(len(keys))),
    ]


def gpridge_macros(csv_dir: Path) -> list[str]:
    """Paired Baker-24 GPRidge statistics quoted in the prose (pairwise vs SOAP arms)."""
    path = csv_dir / "gpridge_descriptors_all_uma.csv"
    if not path.exists():
        return []
    arms = ("vanilla_pair", "rgdesc_soap_resid", "rgdesc_soap_matern52")
    by = {}
    for r in rows(path):
        by.setdefault(r["label"], {})[r["arm"]] = r
    both = sorted(
        k
        for k, v in by.items()
        if all(a in v and truthy(v[a]["converged"]) for a in arms)
    )

    def calls(k: str, a: str) -> int:
        return int(by[k][a]["oracle_calls"])

    def wall(k: str, a: str) -> float:
        return float(by[k][a]["wall_s"])

    van = sum(calls(k, "vanilla_pair") for k in both)
    m52 = sum(calls(k, "rgdesc_soap_matern52") for k in both)
    diffs = [calls(k, "rgdesc_soap_matern52") - calls(k, "vanilla_pair") for k in both]
    hard = [k for k in both if calls(k, "vanilla_pair") >= 30]
    hvan = sum(calls(k, "vanilla_pair") for k in hard)
    hm52 = sum(calls(k, "rgdesc_soap_matern52") for k in hard)
    spread_all = max(
        max(float(by[k][a]["barrier_eV"]) for a in arms)
        - min(float(by[k][a]["barrier_eV"]) for a in arms)
        for k in both
    )
    spread_pm = max(
        abs(
            float(by[k]["vanilla_pair"]["barrier_eV"])
            - float(by[k]["rgdesc_soap_matern52"]["barrier_eV"])
        )
        for k in both
    )
    n = len(diffs)
    mean = sum(diffs) / n
    sd = (sum((d - mean) ** 2 for d in diffs) / (n - 1)) ** 0.5
    srt = sorted(diffs)
    med = srt[n // 2] if n % 2 else 0.5 * (srt[n // 2 - 1] + srt[n // 2])
    vw = sum(wall(k, "vanilla_pair") for k in both)
    mw = sum(wall(k, "rgdesc_soap_matern52") for k in both)

    def barrier(k: str, a: str) -> float:
        return float(by[k][a]["barrier_eV"])

    # One reaction where an arm lands on a different saddle dominates the
    # overall spread, so it is named and the agreement of the rest is
    # reported beside it.
    spreads = sorted(
        (max(barrier(k, a) for a in arms) - min(barrier(k, a) for a in arms), k)
        for k in both
    )
    worst = spreads[-1][1]
    rest = spreads[-2][0] if len(spreads) > 1 else 0.0
    se_extra = sorted(
        (calls(k, "rgdesc_soap_resid") - calls(k, "vanilla_pair"), k) for k in both
    )[-1][1]
    se = sum(calls(k, "rgdesc_soap_resid") for k in both)

    def tt(label: str) -> str:
        return r"\texttt{" + label.replace("_", r"\_") + "}"

    out = [
        macro("GprDescBarrierRestCount", str(len(both) - 1)),
        macro("GprDescBarrierRestSpreadMeV", f"{1000.0 * rest:.1f}"),
        macro("GprDescBarrierWorstLabel", tt(worst)),
        macro("GprDescBarrierWorstVan", f"{barrier(worst, 'vanilla_pair'):.3f}"),
        macro("GprDescBarrierWorstSe", f"{barrier(worst, 'rgdesc_soap_resid'):.3f}"),
        macro(
            "GprDescBarrierWorstMatern",
            f"{barrier(worst, 'rgdesc_soap_matern52'):.3f}",
        ),
        macro("GprDescSeExtraPct", f"{100.0 * (se - van) / van:.1f}"),
        macro("GprDescSeWorstLabel", tt(se_extra)),
        macro("GprDescSeWorstVan", str(calls(se_extra, "vanilla_pair"))),
        macro("GprDescSeWorstSe", str(calls(se_extra, "rgdesc_soap_resid"))),
        macro("GprDescSeWorstMatern", str(calls(se_extra, "rgdesc_soap_matern52"))),
        macro("GprDescTotCutPct", f"{100.0 * (van - m52) / van:.1f}"),
        macro("GprDescHardCount", str(len(hard))),
        macro("GprDescHardCutPct", f"{100.0 * (hvan - hm52) / hvan:.1f}"),
        macro("GprDescWins", str(sum(d < 0 for d in diffs))),
        macro("GprDescTies", str(sum(d == 0 for d in diffs))),
        macro("GprDescLosses", str(sum(d > 0 for d in diffs))),
        macro("GprDescDiffMedian", f"{med:g}"),
        macro("GprDescDiffMean", f"{mean:.2f}"),
        macro("GprDescDiffSd", f"{sd:.2f}"),
        macro("GprDescBarrierSpreadMeV", f"{1000.0 * spread_all:.2f}"),
        macro("GprDescBarrierPairMaternMeV", f"{1000.0 * spread_pm:.2f}"),
        macro("GprDescWallRatioOne", f"{mw / vw:.1f}"),
    ]
    claisen = by.get("17_claisen", {})
    for stem, arm in [
        ("Van", "vanilla_pair"),
        ("Se", "rgdesc_soap_resid"),
        ("Matern", "rgdesc_soap_matern52"),
    ]:
        r = claisen.get(arm)
        if r is None:
            continue
        out.append(macro(f"GprClaisen{stem}Calls", r["oracle_calls"]))
        out.append(macro(f"GprClaisen{stem}WallS", f"{float(r['wall_s']):.1f}"))
        out.append(
            macro(
                f"GprClaisen{stem}TimedOut", "Yes" if truthy(r["timed_out"]) else "No"
            )
        )
        out.append(
            macro(
                f"GprClaisen{stem}Converged", "Yes" if truthy(r["converged"]) else "No"
            )
        )
    # Climbing-image force verification from archived .con trajectories
    # (gprn runs with --converged-force 0.0514221 eV/A = 0.001 Ha/Bohr and
    # --climbing-image-converged-only true; CSV max_force_eV_A records the
    # full-band maximum across non-climbing intermediate images).
    tol_ev_a = 0.0514221
    repo_root = csv_dir.parent.parent
    ci_fmax_vals: list[float] = []
    for r in rows(path):
        cp = repo_root / r["con_path"]
        if not r["con_path"] or not cp.is_file():
            continue
        metas = [
            json.loads(ln)
            for ln in cp.read_text().splitlines()
            if ln.lstrip().startswith("{")
        ]
        if not metas:
            continue
        ci_idx = metas[0].get("neb_summary", {}).get("max_energy_image")
        if ci_idx is not None and 0 <= ci_idx < len(metas) and "fmax" in metas[ci_idx]:
            ci_fmax_vals.append(float(metas[ci_idx]["fmax"]))
    if ci_fmax_vals:
        out.append(macro("GprForceTol", f"{tol_ev_a:.4f}"))
        out.append(macro("GprCiFmaxMax", f"{max(ci_fmax_vals):.4f}"))
        out.append(
            macro(
                "GprCiWithinTolCount",
                str(sum(v <= tol_ev_a for v in ci_fmax_vals)),
            )
        )
        out.append(macro("GprCiTotalCount", str(len(ci_fmax_vals))))
    return out


SPEC_SYSTEMS = [("Claisen", "uma_17_claisen"), ("Da", "uma_09_parentdielsalder")]
SPEC_VARIANTS = [
    ("Cart", "cart_matern52"),
    ("Se", "se_pullback_raw"),
    ("RawMFive", "matern52_pullback_raw"),
    ("RawMSeven", "matern72_pullback_raw"),
    ("MFive", "matern52_spectral"),
    ("MSeven", "matern72_spectral"),
]
ETA_WORDS = {
    4: "Four",
    6: "Six",
    8: "Eight",
    10: "Ten",
    12: "Twelve",
    14: "Fourteen",
    16: "Sixteen",
}


def sci(x: float) -> str:
    """Three significant figures as a math-mode string, e.g. 3.29\\times 10^{5}."""
    mant, exp = f"{x:.2e}".split("e")
    return f"{mant}\\times 10^{{{int(exp)}}}"


def sig3(x: float) -> str:
    """Three significant figures without scientific notation (9.90, 10.3, 102)."""
    if x <= 0:
        return f"{x:.2f}"
    digits = max(0, 2 - int(math.floor(math.log10(x))))
    return f"{x:.{digits}f}"


def bold_text(s: str, on: bool) -> str:
    return f"\\textbf{{{s}}}" if on else s


def bold_math(s: str, on: bool) -> str:
    return f"$\\mathbf{{{s}}}$" if on else f"${s}$"


def spectral_macros(csv_dir: Path) -> list[str]:
    """Joint [E; G] kernel benchmark (Supplementary spectral table and prose).

    Table cells carry their own bold marks: full-rank pullbacks, the lowest
    kappa among pullback kernels, and the lowest LOO energy and force MAE per
    reaction at the printed precision (ties are all bold).
    """
    path = csv_dir / "spectral_kernel_bench.csv"
    if not path.exists():
        return []
    data = {(r["system"], r["variant"]): r for r in rows(path)}
    out = []
    null_counts = []
    for skey, system in SPEC_SYSTEMS:
        vs = {}
        for vkey, variant in SPEC_VARIANTS:
            if (system, variant) not in data:
                raise SystemExit(f"no spectral_kernel_bench row for {system}/{variant}")
            vs[vkey] = data[system, variant]
        e_txt = {k: f"{float(r['loo_e_mae_meV']):.2f}" for k, r in vs.items()}
        f_txt = {k: f"{float(r['loo_f_mae_eV_A']):.4f}" for k, r in vs.items()}
        e_best = min(float(t) for t in e_txt.values())
        f_best = min(float(t) for t in f_txt.values())
        pull = [k for k in vs if k != "Cart"]
        # Compare kappa at the printed precision too, so ties are marked alike.
        kappa_best = min(float(f"{float(vs[k]['kappa_reg']):.2e}") for k in pull)
        for vkey, r in vs.items():
            pre = f"SpecBench{skey}{vkey}"
            rank, dim = int(r["rank_eff"]), int(r["total_dim"])
            kappa = float(r["kappa_reg"])
            out.append(macro(f"{pre}E", e_txt[vkey]))
            out.append(macro(f"{pre}F", f_txt[vkey]))
            out.append(macro(f"{pre}Rank", str(rank)))
            out.append(macro(f"{pre}Dim", str(dim)))
            out.append(macro(f"{pre}Ell", f"{float(r['best_ell']):.3f}"))
            out.append(macro(f"{pre}Kappa", sci(kappa)))
            if "kappa_raw" in r and r["kappa_raw"]:
                kraw = float(r["kappa_raw"])
                kraw_txt = "\\infty" if math.isinf(kraw) else sci(kraw)
                out.append(macro(f"{pre}KappaRaw", kraw_txt))
                out.append(macro(f"{pre}KappaRawCell", f"${kraw_txt}$"))
            if "nlml" in r and r["nlml"]:
                out.append(macro(f"{pre}Nlml", f"{float(r['nlml']):.2f}"))
            out.append(
                macro(
                    f"{pre}RankCell",
                    bold_text(f"{rank}/{dim}", vkey != "Cart" and rank == dim),
                )
            )
            out.append(
                macro(
                    f"{pre}KappaCell",
                    bold_math(
                        sci(kappa),
                        vkey != "Cart" and float(f"{kappa:.2e}") == kappa_best,
                    ),
                )
            )
            out.append(
                macro(
                    f"{pre}ECell",
                    bold_text(e_txt[vkey], float(e_txt[vkey]) == e_best),
                )
            )
            out.append(
                macro(
                    f"{pre}FCell",
                    bold_text(f_txt[vkey], float(f_txt[vkey]) == f_best),
                )
            )
            if vkey in ("MFive", "MSeven"):
                out.append(macro(f"{pre}SigPerp", sci(float(r["residual_sf2"]))))
                out.append(macro(f"{pre}EllPerp", f"{float(r['residual_ell']):.2f}"))
                cart, se = vs["Cart"], vs["Se"]
                out.append(
                    macro(
                        f"{pre}ECutCart",
                        sig3(float(cart["loo_e_mae_meV"]) / float(r["loo_e_mae_meV"])),
                    )
                )
                out.append(
                    macro(
                        f"{pre}ECutSe",
                        sig3(float(se["loo_e_mae_meV"]) / float(r["loo_e_mae_meV"])),
                    )
                )
                out.append(
                    macro(
                        f"{pre}FCutCart",
                        sig3(
                            float(cart["loo_f_mae_eV_A"]) / float(r["loo_f_mae_eV_A"])
                        ),
                    )
                )
                out.append(
                    macro(f"{pre}KappaCutSe", sig3(float(se["kappa_reg"]) / kappa))
                )
        se = vs["Se"]
        null = int(se["total_dim"]) - int(se["rank_eff"])
        null_counts.append((skey, null))
        out.append(macro(f"SpecBench{skey}SeNull", str(null)))
    if len({n for _, n in null_counts}) == 1:
        out.append(macro("SpecBenchSeNull", str(null_counts[0][1])))
    else:
        names = {"Claisen": "Claisen", "Da": "Diels--Alder"}
        out.append(
            macro(
                "SpecBenchSeNull",
                " and ".join(f"{n} ({names[k]})" for k, n in null_counts),
            )
        )
    return out


def dd64_macros(csv_dir: Path) -> list[str]:
    """fp64 versus dd64 Cholesky residuals per reaction, kernel and jitter.

    Cells are ready for the Supplementary table: a failed factorization reads
    FAIL (singular); a dd64 residual is bold when it is a successful solve at
    exact zero jitter. Gain is log10(fp64 residual / dd64 residual).
    """
    path = csv_dir / "rgsafemath_conditioning.csv"
    if not path.exists():
        return []
    reactions = {"Claisen": "Claisen", "DielsAlder": "Da"}
    kernels = {
        "SE_pullback": "Se",
        "Matern52_pullback": "RawMFive",
        "Matern72_pullback": "RawMSeven",
        "Spectral_Matern52": "MFive",
        "Spectral_Matern72": "MSeven",
    }
    out = []
    gains: dict[str, list[float]] = {}
    for r in rows(path):
        rkey = reactions.get(r["reaction"])
        kkey = kernels.get(r["kernel"])
        if rkey is None or kkey is None:
            continue
        eta = float(r["jitter"])
        if eta == 0.0:
            ekey = "Zero"
        else:
            ekey = ETA_WORDS.get(-round(math.log10(eta)))
            if ekey is None:
                raise SystemExit(f"no macro word for jitter {r['jitter']}")
        pre = f"Dd{rkey}{kkey}Eta{ekey}"
        kappa = float(r["kappa_f64"])
        out.append(macro(f"{pre}Kappa", "\\infty" if math.isinf(kappa) else sci(kappa)))
        fp_ok, dd_ok = truthy_int(r["f64_chol_ok"]), truthy_int(r["dd64_chol_ok"])
        fp, dd = float(r["f64_rel_res"]), float(r["dd64_rel_res"])
        fail = "FAIL (singular)"
        if fp_ok:
            out.append(macro(f"{pre}FpRes", sci(fp)))
        if dd_ok:
            out.append(macro(f"{pre}DdRes", sci(dd)))
        out.append(macro(f"{pre}FpCell", f"${sci(fp)}$" if fp_ok else fail))
        out.append(
            macro(
                f"{pre}DdCell",
                bold_math(sci(dd), eta == 0.0) if dd_ok else fail,
            )
        )
        if fp_ok and dd_ok:
            gain = math.log10(fp / dd)
            out.append(macro(f"{pre}Gain", f"{gain:.1f}"))
            out.append(macro(f"{pre}GainCell", f"$10^{{{gain:.1f}}}\\times$"))
            if eta > 0.0:
                gains.setdefault(rkey, []).append(gain)
        else:
            out.append(macro(f"{pre}GainCell", "---"))
    for rkey, g in gains.items():
        out.append(macro(f"Dd{rkey}GainMin", f"{min(g):.1f}"))
        out.append(macro(f"Dd{rkey}GainMax", f"{max(g):.1f}"))
    return out


def truthy_int(v: str) -> bool:
    return v.strip().lower() in ("1", "true")


def theory_macros(csv_dir: Path) -> list[str]:
    """Proposition 1 on the Mueller--Brown model (scripts/fig_metric_theory.py)."""
    cps = csv_dir / "metric_theory_critical_points.csv"
    basins = csv_dir / "metric_theory_basins.csv"
    if not cps.exists() or not basins.exists():
        return []
    pts = rows(cps)
    matched = sum(r["index_euclid"] == r["index_metric"] for r in pts)
    b = rows(basins)[0]
    return [
        macro("TheoryCritCount", str(len(pts))),
        macro("TheoryIndexMatched", str(matched)),
        macro("TheoryBasinChangedPct", f"{float(b['changed_pct']):.0f}"),
        # Grid points per axis, and the starts that descend to a minimum
        # under both metrics (the base of the percentage).
        macro("TheoryBasinGrid", b["grid"]),
        macro("TheoryBasinStarts", f"{int(b['starts']):,}"),
    ]


def source_constant_macros() -> list[str]:
    """Constants of an upstream unit test quoted in the Supplementary text.

    rgdesc crates/rgdesc-core/src/analysis.rs,
    pullback_compensated_gram_preserves_precision_on_canceling_jacobian: the
    right-hand side cancels terms of magnitude 1e13 and the test asserts both
    step components to within 1e-10.
    """
    return [
        macro("PullbackCancelMagnitude", "10^{13}"),
        macro("PullbackCancelTol", "10^{-10}"),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument(
        "--bench-src",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "bench" / "src" / "main.rs",
        help="benchmark harness source, read for the dimer iteration budgets",
    )
    args = ap.parse_args()
    csv_dir = args.results / "csv"
    lines = [
        "% Derived prose macros written by scripts/derived_macros.py; do not edit."
    ]
    lines += mlip_macros(csv_dir)
    lines += theory_macros(csv_dir)
    lines += mlip_table_macros(csv_dir)
    lines += claisen_geometry_macros(args.results / "paths")
    lines += rotation_macros(csv_dir)
    lines += irc_macros(csv_dir, args.results / "stage_logs" / "mlip.log")
    lines += mlip_si_table_macros(csv_dir)
    lines += rotation_si_table_macros(csv_dir)
    lines += neb_si_model_table_macros(csv_dir)
    lines += irc_si_table_macros(csv_dir, args.results / "stage_logs" / "mlip.log")
    lines += rgmin_macros(csv_dir)
    lines += sylvester_macros(csv_dir)
    lines += neb_macros(csv_dir)
    lines += xtb_macros(csv_dir)
    lines += multisaddle_macros(csv_dir)
    lines += multisaddle_seed_macros(csv_dir, args.bench_src)
    lines += spectral_cutoff_macros(csv_dir)
    lines += ocineb_macros(csv_dir)
    lines += gpridge_macros(csv_dir)
    lines += gpridge_si_table_macros(csv_dir)
    lines += spectral_macros(csv_dir)
    lines += dd64_macros(csv_dir)
    lines += source_constant_macros()
    lines.append(macro("ArchiveCsvCount", str(len(list(csv_dir.glob("*.csv"))))))
    lines.append(
        macro(
            "ArchiveTrajCount", str(len(list((args.results / "paths").glob("*.con"))))
        )
    )
    existing_tex = args.results / "macros.tex"
    if existing_tex.exists():
        taken = set(
            re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", existing_tex.read_text())
        )
        mine = [
            re.match(r"\\newcommand\{\\([A-Za-z]+)\}", line).group(1)
            for line in lines[1:]
        ]
        clash = sorted(taken.intersection(mine))
        if clash:
            raise SystemExit(f"macros already defined in macros.tex: {clash}")
    out = args.results / "derived_macros.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines) - 1} macros to {out}")


if __name__ == "__main__":
    main()
