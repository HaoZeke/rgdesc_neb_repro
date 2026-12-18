#!/usr/bin/env python3
"""Load each rgpot engine plugin and evaluate one Baker endpoint.

The engines are opened the way the benchmark harness opens them
(bench/src/main.rs, ``RgpotEngineSurface``): the parameters are a Cap'n Proto
text message encoded with ``capnp encode`` against rgpot's Potentials.capnp,
and the library is driven through the ``rgpot_engine_*`` C ABI with a zero
box. The energy and forces are compared with the eager-model reference in
``--reference`` (written by scripts/mlip/reference.py); the script exits
non-zero when either engine fails to load or misses a tolerance.

Runs in rgpot's ``umaenginebld`` environment (numpy, ase).
"""

from __future__ import annotations

import argparse
import ctypes as C
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from ase.io import read


def encode(capnp: str, schema: Path, struct: str, text: str) -> bytes:
    out = subprocess.run(
        [capnp, "encode", str(schema), struct],
        input=text.encode(),
        capture_output=True,
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(f"capnp encode {struct}: {out.stderr.decode()}")
    return out.stdout


def evaluate(so: Path, cfg: bytes, pos: np.ndarray, z: np.ndarray):
    lib = C.CDLL(str(so))
    lib.rgpot_engine_create.restype = C.c_void_p
    lib.rgpot_engine_create.argtypes = [C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t]
    lib.rgpot_engine_force.restype = C.c_int
    lib.rgpot_engine_force.argtypes = [
        C.c_void_p, C.c_long,
        C.POINTER(C.c_double), C.POINTER(C.c_int),
        C.POINTER(C.c_double), C.POINTER(C.c_double), C.POINTER(C.c_double),
        C.POINTER(C.c_double), C.c_void_p, C.c_void_p,
    ]
    lib.rgpot_engine_destroy.argtypes = [C.c_void_p]
    err = C.create_string_buffer(2048)
    t0 = time.perf_counter()
    pot = lib.rgpot_engine_create(cfg, len(cfg), err, len(err))
    if not pot:
        raise RuntimeError(f"rgpot_engine_create: {err.value.decode(errors='replace')}")
    n = len(z)
    x = np.ascontiguousarray(pos, dtype=np.float64).ravel()
    zz = np.ascontiguousarray(z, dtype=np.int32)
    f = np.zeros(3 * n, dtype=np.float64)
    e = C.c_double(0.0)
    var = C.c_double(0.0)
    box = np.zeros(9, dtype=np.float64)
    t1 = time.perf_counter()
    rc = lib.rgpot_engine_force(
        pot, n,
        x.ctypes.data_as(C.POINTER(C.c_double)), zz.ctypes.data_as(C.POINTER(C.c_int)),
        f.ctypes.data_as(C.POINTER(C.c_double)), C.byref(e), C.byref(var),
        box.ctypes.data_as(C.POINTER(C.c_double)), None, None,
    )
    t2 = time.perf_counter()
    if rc != 0:
        raise RuntimeError(f"rgpot_engine_force returned {rc}")
    lib.rgpot_engine_destroy(pot)
    return e.value, f.reshape(n, 3), {"create_s": t1 - t0, "force_s": t2 - t1}



def _rel(path) -> str:
    """A path relative to the working directory when it lies under it, so
    the committed report names no host directory."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(Path.cwd().resolve()))
    except ValueError:
        return p.name

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capnp", required=True)
    ap.add_argument("--schema", type=Path, required=True)
    ap.add_argument("--uma-so", type=Path, required=True)
    ap.add_argument("--uma-pt2", type=Path, required=True)
    ap.add_argument("--metatomic-so", type=Path, required=True)
    ap.add_argument("--petmad", type=Path, required=True)
    ap.add_argument("--structure", type=Path, required=True)
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--spin", type=int, default=1)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--energy-tol", type=float, required=True)
    ap.add_argument("--force-tol", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    atoms = read(str(args.structure), format="eon")
    pos = atoms.get_positions()
    z = atoms.get_atomic_numbers()
    ref = json.loads(args.reference.read_text())

    cases = {
        "uma": (
            args.uma_so, "UmaParams",
            f'(modelPath = "{args.uma_pt2.resolve()}", device = "cpu", taskName = "omol", '
            f"charge = {args.charge}, spin = {args.spin}, intraopThreads = 1, interopThreads = 1)",
        ),
        "metatomic": (
            args.metatomic_so, "MetatomicParams",
            f'(modelPath = "{args.petmad.resolve()}", device = "cpu", lengthUnit = "angstrom", '
            "checkConsistency = false, intraopThreads = 1, interopThreads = 1)",
        ),
    }
    report = {"structure": _rel(args.structure), "natoms": int(len(z)), "engines": {}}
    ok = True
    for name, (so, struct, text) in cases.items():
        row: dict = {"library": _rel(so)}
        try:
            cfg = encode(args.capnp, args.schema, struct, text)
            energy, forces, timing = evaluate(so, cfg, pos, z)
            r = ref[name]
            d_e = abs(energy - r["energy_eV"])
            d_f = float(np.max(np.abs(forces - np.asarray(r["forces_eV_A"]))))
            passed = d_e <= args.energy_tol and d_f <= args.force_tol
            row.update(
                energy_eV=energy, ref_energy_eV=r["energy_eV"], abs_dE_eV=d_e,
                max_abs_dF_eV_A=d_f, passed=passed, **timing,
            )
        except Exception as exc:  # noqa: BLE001 - report every engine
            row.update(passed=False, error=str(exc))
        ok &= bool(row["passed"])
        report["engines"][name] = row
        print(f"[{name}] {json.dumps(row)}", flush=True)
    report["tolerances"] = {"energy_eV": args.energy_tol, "force_eV_A": args.force_tol}
    report["passed"] = ok
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
