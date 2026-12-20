#!/usr/bin/env python3
"""Merge Baker-24 GPRidge shard CSVs into the tables a serial run writes.

``bench_gpridge_descriptors.py`` runs one arm over a list of reactions, so the
Baker-24 benchmark can run as independent shards (arm x reaction subset). This
script restores the serial layout: reaction-major, arm-minor, in the order of
``DEFAULT_REACTIONS``. It writes ``gpridge_descriptors_all_uma.csv`` and the two
per-arm tables the figures read.
"""

import argparse
import csv
from pathlib import Path

from bench_gpridge_descriptors import DEFAULT_REACTIONS

ARMS = [
    "vanilla_pair",
    "rgdesc_soap_resid",
    "rgdesc_soap_matern52",
    "metric_soap",
    "metric_soap_only",
]
SPLITS = {
    "gpridge_descriptors_uma.csv": {"vanilla_pair", "rgdesc_soap_resid"},
    "gpridge_descriptors_matern52_uma.csv": {"rgdesc_soap_matern52"},
    "gpridge_descriptors_metric_uma.csv": {"metric_soap", "metric_soap_only"},
}


def write(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def repo_relative(con_path: str) -> str:
    """Store a path under ``results/paths`` relative to the repository root.

    Shards write absolute paths on the host they ran on; the archived tables
    carry the location inside the repository, as a serial run does.
    """
    marker = "/results/paths/"
    if marker in con_path:
        return "results/paths/" + con_path.split(marker, 1)[1]
    return con_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shards", type=Path, help="directory of shard CSVs")
    ap.add_argument("--csv-dir", type=Path, default=Path("results/csv"))
    args = ap.parse_args()
    rows = []
    for f in sorted(args.shards.glob("*.csv")):
        rows += list(csv.DictReader(f.open()))
    for r in rows:
        r["con_path"] = repo_relative(r.get("con_path", ""))
    rows.sort(key=lambda r: (DEFAULT_REACTIONS.index(r["label"]), ARMS.index(r["arm"])))
    seen = {(r["label"], r["arm"]) for r in rows}
    arms = [arm for arm in ARMS if any(r["arm"] == arm for r in rows)]
    want = {(lab, arm) for lab in DEFAULT_REACTIONS for arm in arms}
    if seen != want or len(rows) != len(want):
        raise SystemExit(
            f"missing {sorted(want - seen)} duplicated {len(rows) - len(seen)}"
        )
    write(args.csv_dir / "gpridge_descriptors_all_uma.csv", rows)
    for name, keep in SPLITS.items():
        part = [r for r in rows if r["arm"] in keep]
        if part:
            write(args.csv_dir / name, part)
    print(f"merged {len(rows)} rows from {args.shards}")


if __name__ == "__main__":
    main()
