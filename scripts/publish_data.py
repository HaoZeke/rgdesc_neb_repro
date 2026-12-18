#!/usr/bin/env python3
"""Archive benchmark outputs into a PRIVATE Hugging Face dataset and update data-manifest.json."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARD_PATH = ROOT / "docs" / "HF_DATASET_CARD.md"
SKIP_PARTS = {
    ".git",
    ".pixi",
    ".snakemake",
    "__pycache__",
    "dist",
    "target",
    "slurm-logs",
    "wbo_cache",
}
SKIP_NAMES = {
    "unit_tests.ok",
    "lock.mdb",
}


def archived_file(path: Path, results_dir: Path) -> bool:
    if not path.is_file() or path.name.startswith("."):
        return False
    relative = path.relative_to(results_dir)
    if any(part in SKIP_PARTS for part in relative.parts):
        return False
    if path.name in SKIP_NAMES:
        return False
    if (
        relative.parts
        and relative.parts[0] == "figures_native"
        and path.suffix == ".pdf"
        and (results_dir / "figures" / path.name).is_file()
    ):
        return False
    return True


def collect_files(results_dir: Path) -> list[dict]:
    entries: list[dict] = []
    for path in sorted(results_dir.rglob("*")):
        if not archived_file(path, results_dir):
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


def build_summary(files: list[dict]) -> dict:
    counts: dict[str, int] = {}
    total_bytes = 0
    for entry in files:
        top = entry["path"].split("/", 1)[0]
        counts[top] = counts.get(top, 0) + 1
        total_bytes += entry["bytes"]
    return {
        "total_files": len(files),
        "total_bytes": total_bytes,
        "trajectories_con": sum(
            1
            for entry in files
            if entry["path"].startswith("paths/") and entry["path"].endswith(".con")
        ),
        "readcon_db_files": sum(
            1 for entry in files if entry["path"].startswith("corpus/")
        ),
        "csv_tables": sum(
            1
            for entry in files
            if entry["path"].startswith("csv/") and entry["path"].endswith(".csv")
        ),
        "figures_pdf": sum(
            1
            for entry in files
            if entry["path"].startswith("figures/") and entry["path"].endswith(".pdf")
        ),
        "figure_provenance_json": sum(
            1
            for entry in files
            if entry["path"].startswith("figures_native/")
            and entry["path"].endswith(".provenance.json")
        ),
        "check_reports_json": sum(
            1
            for entry in files
            if entry["path"].startswith("checks/") and entry["path"].endswith(".json")
        ),
        "macros_tex": sum(1 for entry in files if entry["path"] == "macros.tex"),
        "category_counts": dict(sorted(counts.items())),
    }


def render_dataset_card(files: list[dict]) -> str:
    summary = build_summary(files)
    inventory = "\n".join(
        f"- `{name}`: {count} files"
        for name, count in summary["category_counts"].items()
    )
    if CARD_PATH.is_file():
        base = CARD_PATH.read_text(encoding="utf-8").rstrip()
    else:
        base = (
            "---\n"
            "pretty_name: Descriptor-space NEB reproducibility records\n"
            "license: cc-by-4.0\n"
            "---\n\n"
            "# Descriptor-space NEB reproducibility records\n\n"
            "Benchmark archive for `HaoZeke/rgdesc_neb_repro`.\n"
        )
    return (
        f"{base}\n\n"
        "## Archived file inventory\n\n"
        f"{inventory}\n\n"
        f"Total: {summary['total_files']} files ({summary['total_bytes']} bytes).\n"
    )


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
    parser.add_argument(
        "--public",
        action="store_true",
        help="Release: upload, then make the dataset public (default keeps it private)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inventory and dataset card locally without contacting Hugging Face",
    )
    args = parser.parse_args()

    manifest_path = ROOT / "data-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = collect_files(args.directory)
    if not files:
        raise RuntimeError(f"No files found under {args.directory}")

    summary = build_summary(files)
    card_text = render_dataset_card(files)

    if args.dry_run:
        print(
            f"[dry-run] repo_id={args.repo_id} (public={args.public}), "
            f"files={summary['total_files']}, bytes={summary['total_bytes']}, "
            f"card_bytes={len(card_text.encode('utf-8'))}"
        )
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    operations = [
        CommitOperationAdd(
            path_in_repo=entry["path"],
            path_or_fileobj=(args.directory / entry["path"]).read_bytes(),
        )
        for entry in files
    ]
    operations.append(
        CommitOperationAdd(
            path_in_repo="README.md",
            path_or_fileobj=card_text.encode("utf-8"),
        )
    )

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="dataset", private=True, exist_ok=True)
    repo_info = api.repo_info(args.repo_id, repo_type="dataset")
    if repo_info.private is not True and not args.public:
        raise RuntimeError(
            f"Refusing upload: dataset {args.repo_id} is public; pass --public "
            "to upload a release to a public dataset"
        )
    revision = api.create_commit(
        repo_id=args.repo_id,
        repo_type="dataset",
        operations=operations,
        commit_message=f"Archive rgdesc NEB benchmark records (v{manifest['version']})",
    ).oid

    manifest["dataset"] = args.repo_id
    if args.public:
        api.update_repo_settings(args.repo_id, repo_type="dataset", private=False)
    manifest["dataset_visibility"] = "public" if args.public else "private"
    manifest["dataset_revision"] = revision
    manifest["summary"] = summary
    manifest["files"] = files
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"https://huggingface.co/datasets/{args.repo_id}/tree/{revision}")


if __name__ == "__main__":
    main()
