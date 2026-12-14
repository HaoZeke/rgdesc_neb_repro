"""Archive benchmark outputs into a PRIVATE Hugging Face dataset and update data-manifest.json."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[1]


def collect_files(results_dir: Path) -> list[dict]:
    entries = []
    for path in sorted(results_dir.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        rel = path.relative_to(results_dir).as_posix()
        data = path.read_bytes()
        entries.append(
            {
                "path": rel,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "repo_id",
        nargs="?",
        default="rgoswami/rgdesc-neb-repro",
        help="Hugging Face dataset repo_id (default: rgoswami/rgdesc-neb-repro)",
    )
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=ROOT / "results",
        help="Directory containing archived benchmark files",
    )
    args = parser.parse_args()

    manifest_path = ROOT / "data-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    files = collect_files(args.directory)
    if not files:
        raise RuntimeError(f"No files found under {args.directory}")

    operations = [
        CommitOperationAdd(
            path_in_repo=entry["path"],
            path_or_fileobj=(args.directory / entry["path"]).read_bytes(),
        )
        for entry in files
    ]
    card = (
        "# rgdesc + rgsaddle benchmark results\n\n"
        "Descriptor scaling, Riemannian pullback conditioning, and NEB convergence records.\n"
        "Private pre-publication archive accompanying `HaoZeke/rgdesc_neb_repro`.\n"
    )
    operations.append(
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode())
    )

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="dataset", private=True, exist_ok=True)
    if api.repo_info(args.repo_id, repo_type="dataset").private is not True:
        raise RuntimeError(
            f"Refusing upload: dataset {args.repo_id} MUST be private before pre-publication upload"
        )
    revision = api.create_commit(
        repo_id=args.repo_id,
        repo_type="dataset",
        operations=operations,
        commit_message="Archive rgdesc + rgsaddle benchmark results",
    ).oid

    manifest["dataset"] = args.repo_id
    manifest["dataset_visibility"] = "private"
    manifest["dataset_revision"] = revision
    manifest["files"] = files
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"https://huggingface.co/datasets/{args.repo_id}/tree/{revision}")


if __name__ == "__main__":
    main()
