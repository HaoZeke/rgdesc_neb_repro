#!/usr/bin/env python3
"""Write SHA-256 inventories and a deterministic Zenodo tarball.

The gzip header and tar member metadata use a fixed timestamp so two runs on
the same repository state produce identical archive bytes.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import re
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# pixi.toml is the one place the release version is written.
VERSION = re.search(
    r'^version\s*=\s*"([^"]+)"', (ROOT / "pixi.toml").read_text(), re.MULTILINE
).group(1)
NAME = f"rgdesc-neb-repro-v{VERSION}"
# 2026-01-01 00:00:00 UTC. Kept constant for reproducible archive bytes.
STAMP = 1767225600
SKIP_PARTS = {
    ".git",
    ".pixi",
    ".snakemake",
    "__pycache__",
    "dist",
    "target",
    "slurm-logs",
    "stage_logs",
    "wbo_cache",
}
SKIP_NAMES = {
    "unit_tests.ok",
    "lock.mdb",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def skipped(path: Path) -> bool:
    if any(part in SKIP_PARTS for part in path.parts):
        return True
    if path.name in SKIP_NAMES:
        return True
    # readcon-db index written beside each trajectory; rebuilt on demand.
    if any(part.endswith(".con.corpus") for part in path.parts):
        return True
    if path.name.startswith(".") and path.name != ".zenodo.json":
        return True
    return False


def result_files() -> list[str]:
    results = ROOT / "results"
    chosen: list[str] = []
    for path in sorted(results.rglob("*")):
        if not path.is_file() or skipped(path):
            continue
        relative = path.relative_to(results)
        if (
            relative.parts
            and relative.parts[0] == "figures_native"
            and path.suffix == ".pdf"
            and (results / "figures" / path.name).is_file()
        ):
            continue
        chosen.append(path.relative_to(ROOT).as_posix())
    return chosen


def write_checksums(paths: list[str]) -> dict[str, str]:
    repo_lines: list[str] = []
    record_lines: list[str] = []
    digests: dict[str, str] = {}
    for rel in paths:
        digest = sha256_file(ROOT / rel)
        digests[rel] = digest
        repo_lines.append(f"{digest}  {rel}\n")
        record_lines.append(f"{digest}  {rel.removeprefix('results/')}\n")
    (ROOT / "SHA256SUMS").write_text("".join(repo_lines), encoding="utf-8")
    records = ROOT / "config" / "records.sha256"
    records.parent.mkdir(parents=True, exist_ok=True)
    records.write_text("".join(record_lines), encoding="utf-8")
    return digests


def archive_paths() -> list[str]:
    named = [
        "Snakefile",
        "pixi.toml",
        "pixi.lock",
        "README.md",
        "CITATION.cff",
        ".zenodo.json",
        "data-manifest.json",
        "SHA256SUMS",
        "config/records.sha256",
    ]
    collected = list(named)
    for folder in ("config", "docs", "profiles", "scripts"):
        folder_path = ROOT / folder
        if not folder_path.is_dir():
            continue
        for path in sorted(folder_path.rglob("*")):
            if path.is_file() and not skipped(path):
                collected.append(path.relative_to(ROOT).as_posix())
    collected.append("bench/Cargo.toml")
    source = ROOT / "bench" / "src"
    if source.is_dir():
        for path in sorted(source.rglob("*")):
            if path.is_file() and not skipped(path):
                collected.append(path.relative_to(ROOT).as_posix())
    bench = ROOT / "bench"
    for pattern in ("*.cpp", "*.sh"):
        for path in sorted(bench.glob(pattern)):
            if path.is_file() and not skipped(path):
                collected.append(path.relative_to(ROOT).as_posix())
    collected.extend(result_files())
    unique = sorted(set(collected))
    missing = [rel for rel in unique if not (ROOT / rel).is_file()]
    if missing:
        raise SystemExit("missing archive members: " + ", ".join(missing))
    return unique


def write_member(archive: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(f"{NAME}/{name}")
    info.mtime = STAMP
    info.size = len(data)
    info.mode = 0o755 if name.endswith(".sh") else 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.type = tarfile.REGTYPE
    archive.addfile(info, io.BytesIO(data))


def verify_archive(target: Path, expected_hashes: dict[str, str]) -> None:
    seen: set[str] = set()
    prefix = f"{NAME}/"
    with tarfile.open(target, mode="r|gz") as archive:
        for member in archive:
            if not member.name.startswith(prefix) or not member.isfile():
                raise ValueError(f"unexpected archive member: {member.name}")
            rel = member.name.removeprefix(prefix)
            if rel in seen:
                raise ValueError(f"duplicate archive member: {rel}")
            extracted = archive.extractfile(member)
            if extracted is None:
                raise ValueError(f"unreadable archive member: {rel}")
            actual = hashlib.sha256(extracted.read()).hexdigest()
            if actual != expected_hashes.get(rel):
                raise ValueError(f"checksum mismatch inside archive for {rel}")
            seen.add(rel)
    if seen != set(expected_hashes):
        missing = sorted(set(expected_hashes) - seen)
        extra = sorted(seen - set(expected_hashes))
        raise ValueError(
            f"archive membership mismatch (missing={missing[:5]}, extra={extra[:5]})"
        )


def package() -> Path:
    paths = archive_paths()
    dist = ROOT / "dist"
    dist.mkdir(parents=True, exist_ok=True)
    target = dist / f"{NAME}.tar.gz"
    member_hashes: dict[str, str] = {}
    with target.open("wb") as stream:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=stream, mtime=STAMP
        ) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as archive:
                for rel in paths:
                    data = (ROOT / rel).read_bytes()
                    member_hashes[rel] = hashlib.sha256(data).hexdigest()
                    write_member(archive, rel, data)
    verify_archive(target, member_hashes)
    digest = sha256_file(target)
    sidecar = dist / f"{NAME}.tar.gz.sha256"
    sidecar.write_text(f"{digest}  dist/{NAME}.tar.gz\n", encoding="utf-8")
    size_bytes = target.stat().st_size
    print(
        f"Packed and verified {len(paths)} files into {target.relative_to(ROOT)} "
        f"({size_bytes} bytes, sha256={digest})"
    )
    return target


def main() -> None:
    results = result_files()
    write_checksums(results)
    print(f"Wrote {len(results)} digests to SHA256SUMS and config/records.sha256")
    package()


if __name__ == "__main__":
    main()
