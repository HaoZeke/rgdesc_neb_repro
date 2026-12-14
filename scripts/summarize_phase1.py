"""Aggregate Phase-1 CSV outputs and metadata into results/checks/phase1_summary.json."""

import argparse
import json
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    meta = json.loads((args.results / "checks" / "scaling_meta.json").read_text())
    scaling = pd.read_csv(args.results / "csv" / "descriptor_scaling.csv")
    pullback = pd.read_csv(args.results / "csv" / "pullback_conditioning.csv")
    neb = pd.read_csv(args.results / "csv" / "neb_comparison.csv")

    summary = {
        "rgsaddle_version": meta["rgsaddle_version"],
        "rgdesc_core_version": meta["rgdesc_core_version"],
        "rgdesc_conf_version": meta["rgdesc_conf_version"],
        "worst_fd_jacobian_error": meta["worst_fd_jacobian_error"],
        "worst_e3_permutation_invariance_error": meta["worst_e3_permutation_invariance_error"],
        "scaling_rows": int(len(scaling)),
        "pullback_rows": int(len(pullback)),
        "neb_total_runs": int(len(neb)),
        "neb_converged_runs": int(neb["converged"].sum()),
    }
    out = args.results / "checks" / "phase1_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
