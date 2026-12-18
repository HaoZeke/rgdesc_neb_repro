#!/usr/bin/env python3
"""Fetch the UMA checkpoint and its references into the Hugging Face cache.

Runs in rgpot's ``umaexport`` pixi environment, on a host with network
access, before any package is traced. It resolves the checkpoint exactly as
``scripts/export_uma_aoti.py`` does (the repository, file and revision that
fairchem pins for the model), loads the isolated-atom references the export
compares against, and writes their provenance to ``--out``. The tracing jobs
then run with ``HF_HUB_OFFLINE=1`` and read the same cache.

The facebook/UMA repository is gated: huggingface_hub reads the token from
its default location (``~/.cache/huggingface/token``). This script never
reads, prints or writes the token.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rgpot", type=Path, required=True, help="rgpot checkout")
    ap.add_argument("--model", default="uma-s-1p1")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(args.rgpot.resolve() / "scripts"))
    import export_uma_aoti as exp  # noqa: E402

    src = exp.resolve_checkpoint(None, args.model, environ={})
    exp._hf_references(args.model)
    record = {"model": args.model, **src.metadata()}
    record["checkpoint_sha256"] = src.sha256
    record["checkpoint_bytes"] = src.path.stat().st_size
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
