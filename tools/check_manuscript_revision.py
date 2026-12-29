"""Check manuscript numeric provenance, value references and optional build/release gates.

This is a read-only check of research outputs. Its only optional write is a
validation report within the specified manuscript's generated directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ("main", "main_highlighted", "response_to_reviewers", "cover_letter", "previously_published_statement")


def release_state(metadata: str) -> tuple[bool, bool]:
    final = bool(re.search(r"^\\revisionreleasefinaltrue\s*$", metadata, re.M))
    fields = dict(re.findall(r"\\newcommand\{\\(RevisionReleaseTag|RevisionReleaseURL|RevisionArchiveDOI)\}\{([^}]+)\}", metadata))
    complete = len(fields) == 3 and not any("pending" in value.lower() or "[" in value or "]" in value for value in fields.values())
    complete = bool(complete and fields.get("RevisionReleaseURL", "").startswith("https://") and re.fullmatch(r"10\.\d{4,9}/\S+", fields.get("RevisionArchiveDOI", "")))
    return final, complete


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(directory: Path, require_build: bool, require_release: bool) -> dict:
    errors: list[str] = []
    manifest = json.loads((directory / "generated/assets_manifest.json").read_text(encoding="utf-8"))
    sources = manifest["source_sha256"]
    for name, expected in sources.items():
        path = ROOT / name
        if not path.is_file() or sha256(path) != expected:
            errors.append(f"Scientific source missing or changed: {name}")
    assets = manifest.get("outputs", {})
    for name, expected in assets.items():
        path = directory / "generated" / name
        if not path.is_file() or sha256(path) != expected:
            errors.append(f"Generated numerical asset missing or changed: {name}")
    values = (directory / "generated/revision_values.tex").read_text(encoding="utf-8")
    defined = set(re.findall(r"revvalue@(.+?)\\endcsname", values))
    defined.discard("#1")
    # Check every source table and manuscript component, including the highlighted copy.
    used: set[str] = set()
    for path in list(directory.glob("*.tex")) + list((directory / "generated/tables").glob("*.tex")):
        used.update(re.findall(r"\\RevisionValue\{([^}]+)\}", path.read_text(encoding="utf-8")))
    for name in sorted(used - defined):
        errors.append(f"Undefined manuscript numeric value: {name}")
    builds = {}
    for name in DOCUMENTS:
        log = directory / (name + ".log")
        pdf = directory / (name + ".pdf")
        if not log.exists() or not pdf.exists():
            builds[name] = {"checked": False}
            if require_build:
                errors.append(f"Missing completed PDF/log: {name}")
            continue
        text = log.read_text(encoding="utf-8", errors="replace")
        problems = re.findall(r"^(?:LaTeX(?: Font)? Warning|Package [^\n]+ Warning|pdfTeX warning|Overfull|!|[^\n]*LaTeX Error:)[^\n]*", text, re.M)
        if "Fatal error" in text or "Output written on" not in text:
            problems.append("Build did not finish successfully")
        builds[name] = {"checked": True, "problems": problems, "underfull_diagnostics": len(re.findall(r"^Underfull", text, re.M))}
        errors.extend(f"{name}: {problem}" for problem in problems)
    metadata = (directory / "release_metadata.tex").read_text(encoding="utf-8")
    release_final, release_complete = release_state(metadata)
    if require_release and (not release_final or not release_complete):
        errors.append("Publish the revised release and insert its actual tag/URL/DOI before submission")
    return {
        "ok": not errors,
        "source_hashes_checked": len(sources),
        "generated_assets_checked": len(assets),
        "defined_numeric_values": len(defined),
        "referenced_numeric_values": len(used),
        "release_marked_final": release_final,
        "release_metadata_complete": release_complete,
        "builds": builds,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript-dir", type=Path, required=True)
    parser.add_argument("--require-build", action="store_true")
    parser.add_argument("--require-release", action="store_true")
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()
    result = check(args.manuscript_dir.resolve(), args.require_build, args.require_release)
    if args.write_report:
        (args.manuscript_dir / "generated/revision_validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
