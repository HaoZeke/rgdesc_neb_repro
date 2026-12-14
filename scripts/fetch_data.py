"""Fetch and SHA-256 verify archived benchmark files from the pinned Hugging Face dataset."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    manifest = json.loads((ROOT / "data-manifest.json").read_text())
    repo_id = manifest["dataset"]
    revision = manifest.get("dataset_revision")
    if not revision:
        raise RuntimeError("data-manifest.json has no pinned dataset_revision yet")

    args.dest.mkdir(parents=True, exist_ok=True)
    for entry in manifest["files"]:
        cached = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=entry["path"],
            revision=revision,
        )
        out = args.dest / entry["path"]
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached, out)
        digest = hashlib.sha256(out.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {out}: {digest} != {entry['sha256']}")
    print(f"Fetched and verified {len(manifest['files'])} files from {repo_id}@{revision[:10]}")


if __name__ == "__main__":
    main()
