"""Verify and package the manuscript release without fitting or submitting jobs.

Run from the repository root. The release manifest is immutable evidence;
verification does not regenerate it. Packaging uses the exact Git-visible
working-tree bytes plus the explicitly listed archive-only evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "release/evidence_manifest.json"
ARCHIVE_MANIFEST = "release/archive_manifest.json"
LIMIT = 100 * 1024**2
CHUNK = 1024**2


def safe_relative(name: str) -> str:
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or "\\" in name or ":" in name
            or ".." in path.parts or path.as_posix() != name):
        raise ValueError(f"Unsafe archive path: {name}")
    return name


def info(path: Path) -> dict:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Expected a regular file: {path}")
    with path.open("rb") as stream:
        return {"bytes": path.stat().st_size,
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def load_manifest(root: Path) -> dict:
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if manifest["version"] != "2.0.0":
        raise ValueError("Unexpected release version")
    for name, record in manifest["files"].items():
        safe_relative(name)
        if record["scope"] not in {"github", "archive"}:
            raise ValueError(f"Unknown distribution scope: {name}")
    return manifest


def exact(path: Path, expected: dict) -> None:
    if info(path) != {key: expected[key] for key in ("bytes", "sha256")}:
        raise ValueError(f"Release evidence changed: {path}")


def verify_evidence(root: Path, scope: str) -> dict:
    manifest = load_manifest(root)
    records = manifest["files"]
    selected = {name: record for name, record in records.items()
                if record["scope"] == "github" or scope == "full"}
    for name, record in selected.items():
        exact(root / name, record)
    paper = json.loads((root / "release/manuscript_assets_manifest.json")
                       .read_text(encoding="utf-8"))
    for name, digest in paper["source_sha256"].items():
        if records[name]["sha256"] != digest:
            raise ValueError(f"Manuscript source mismatch: {name}")
        if scope == "full" and name not in selected:
            raise ValueError(f"Missing manuscript evidence: {name}")
    result = {"scope": scope, "verified_files": len(selected),
              "manuscript_source_hashes": len(paper["source_sha256"]),
              "verified_bytes": sum(x["bytes"] for x in selected.values())}
    print(json.dumps(result, indent=2))
    return manifest


def git_paths(root: Path) -> set[str]:
    raw = subprocess.check_output(
        ["git", "-c", "core.quotepath=false", "ls-files", "--cached",
         "--others", "--exclude-standard", "-z"], cwd=root)
    return {safe_relative(name) for name in raw.decode("utf-8").split("\0") if name}


def forbidden(name: str) -> bool:
    path = PurePosixPath(name)
    return (
        name in {"AGENTS.md", "PLAN_STATUS.md", "plan-for-julio.md", ARCHIVE_MANIFEST}
        or any(part in {".git", ".venv", "venv", "__pycache__", ".pareto-dependencies"}
               for part in path.parts)
        or (name.startswith("src/datasets/") and path.name.lower() != "readme.md")
        or (name.startswith("src/outputs/leakage/") and "/tasks/" in name)
    )


def candidate(root: Path, manifest: dict) -> set[str]:
    paths = git_paths(root)
    records = manifest["files"]
    archive_only = {n for n, r in records.items() if r["scope"] == "archive"}
    public = set(records) - archive_only
    if missing := public - paths:
        raise ValueError(f"Git-visible evidence missing: {sorted(missing)}")
    if exposed := archive_only & paths:
        raise ValueError(f"Archive-only evidence is Git-visible: {sorted(exposed)}")
    revision_prefixes = (
        "src/outputs/grouped_cv/", "src/outputs/mcc_all/",
        "src/outputs/codes/", "src/outputs/leakage/", "src/outputs/ranking/",
        "src/outputs/pareto/", "src/outputs/revision_assessment/",
        "src/outputs/revision_audit/",
    )
    for name in sorted(paths):
        if name.startswith(revision_prefixes) and name not in public:
            raise ValueError(f"Unlisted revision artifact: {name}")
        path = root / name
        if forbidden(name) or not path.is_file() or path.is_symlink():
            raise ValueError(f"Unexpected Git candidate: {name}")
        if path.stat().st_size >= LIMIT:
            raise ValueError(f"Git file exceeds publication limit: {name}")
        if path.suffix in {".sh", ".sbatch"} and b"\r\n" in path.read_bytes():
            raise ValueError(f"Script line endings would change: {name}")
    print(json.dumps({"github_files": len(paths), "github_bytes":
                      sum((root / n).stat().st_size for n in paths)}, indent=2))
    return paths


def package(root: Path, output: Path) -> None:
    manifest = verify_evidence(root, "full")
    files = candidate(root, manifest) | set(manifest["files"])
    output = output.resolve()
    if output.is_relative_to(root.resolve()):
        raise ValueError("Write the release ZIP outside the repository")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    with zipfile.ZipFile(output, mode="x", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=4, allowZip64=True) as archive:
        for index, name in enumerate(sorted(files), 1):
            if forbidden(name):
                raise ValueError(f"Forbidden archive member: {name}")
            digest = hashlib.sha256()
            size = 0
            with (root / name).open("rb") as source, archive.open(
                    name, "w", force_zip64=True) as target:
                while data := source.read(CHUNK):
                    target.write(data)
                    digest.update(data)
                    size += len(data)
            records[name] = {"bytes": size, "sha256": digest.hexdigest()}
            if name in manifest["files"]:
                expected = manifest["files"][name]
                if records[name] != {k: expected[k] for k in ("bytes", "sha256")}:
                    raise ValueError(f"Evidence changed during packaging: {name}")
            if index % 250 == 0:
                print(f"Packaged {index}/{len(files)}", flush=True)
        archive.writestr(ARCHIVE_MANIFEST, json.dumps(
            {"version": manifest["version"], "files": records}, indent=2) + "\n")
    verify_zip(output)
    receipt = output.with_name(output.name + ".sha256")
    with receipt.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(f"{info(output)['sha256']}  {output.name}\n")
    print(f"PACKAGE_COMPLETE {output}")


def verify_zip(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate archive members")
        for name in names:
            safe_relative(name)
            if name != ARCHIVE_MANIFEST and forbidden(name):
                raise ValueError(f"Forbidden archive member: {name}")
        records = json.loads(archive.read(ARCHIVE_MANIFEST))["files"]
        if set(names) != set(records) | {ARCHIVE_MANIFEST}:
            raise ValueError("Archive member list differs from manifest")
        evidence = json.loads(archive.read(MANIFEST))["files"]
        for name, record in evidence.items():
            if records[name] != {k: record[k] for k in ("bytes", "sha256")}:
                raise ValueError(f"Archive evidence differs: {name}")
        for name, expected in records.items():
            with archive.open(name) as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != expected["sha256"] or archive.getinfo(name).file_size != expected["bytes"]:
                raise ValueError(f"Archive member changed: {name}")
    print(f"ZIP_VERIFIED files={len(records)} bytes={path.stat().st_size}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--scope", choices=("github", "full"), default="github")
    sub.add_parser("check-git")
    pack = sub.add_parser("package")
    pack.add_argument("--output", type=Path, required=True)
    zip_check = sub.add_parser("verify-zip")
    zip_check.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        verify_evidence(ROOT, args.scope)
    elif args.action == "check-git":
        candidate(ROOT, verify_evidence(ROOT, "github"))
    elif args.action == "package":
        package(ROOT, args.output)
    elif args.action == "verify-zip":
        verify_zip(args.path)


if __name__ == "__main__":
    main()
