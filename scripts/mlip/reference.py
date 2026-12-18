#!/usr/bin/env python3
"""Eager-model energy and forces for one Baker endpoint, the mlip_smoke reference.

``--backend uma`` runs in rgpot's ``umaexport`` environment and evaluates
FAIRChemCalculator through rgpot's exporter helpers, in the dtype and with
the merged expert mix the packages are traced with, on the checkpoint in the
offline Hugging Face cache. ``--backend petmad`` runs in gpridge's
``petmad-assets`` environment and evaluates the PET-MAD TorchScript model
through the metatomic ASE calculator. Neither path touches an rgpot engine,
so the engines are checked against an independent evaluation of the same
weights.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def uma(args) -> tuple[float, np.ndarray, dict]:
    sys.path.insert(0, str(args.rgpot.resolve() / "scripts"))
    import export_uma_aoti as exp  # noqa: E402

    from ase.io import read

    # rgpot's .con loader needs readcon, which the umaexport environment does
    # not carry; ASE's eon reader gives the same atoms, and _ensure_box puts
    # them in the 25 A molecular box the packages are traced with.
    atoms = read(str(args.structure), format="eon")
    atoms.set_cell(None)
    atoms.set_pbc(False)
    atoms = exp._ensure_box(atoms)
    atoms.info["charge"] = args.charge
    atoms.info["spin"] = args.spin
    src = exp.resolve_checkpoint(None, args.model, environ={})
    e, f, _ = exp.ase_reference(
        atoms, args.model, "cpu", task_name=args.task, dtype_name=args.dtype, checkpoint=src
    )
    return e, f, {"checkpoint_sha256": src.sha256, "dtype": args.dtype, "task": args.task}


def petmad(args) -> tuple[float, np.ndarray, dict]:
    from ase.io import read
    from metatomic.torch.ase_calculator import MetatomicCalculator

    atoms = read(str(args.structure), format="eon")
    atoms.set_pbc(False)
    atoms.set_cell(None)
    atoms.calc = MetatomicCalculator(str(args.model_path), device="cpu")
    return (
        float(atoms.get_potential_energy()),
        np.asarray(atoms.get_forces(), dtype=np.float64),
        {"model_path": Path(args.model_path).name},
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("uma", "petmad"), required=True)
    ap.add_argument("--structure", type=Path, required=True)
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--spin", type=int, default=1)
    ap.add_argument("--rgpot", type=Path)
    ap.add_argument("--model", default="uma-s-1p1")
    ap.add_argument("--task", default="omol")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--model-path", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    energy, forces, meta = (uma if args.backend == "uma" else petmad)(args)
    record = {
        "backend": args.backend,
        "structure": args.structure.name,
        "energy_eV": energy,
        "forces_eV_A": forces.tolist(),
        **meta,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "forces_eV_A"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
