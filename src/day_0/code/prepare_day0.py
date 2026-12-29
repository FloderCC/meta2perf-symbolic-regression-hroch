"""Count the actual source CSV records and document the implemented codes."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import platform
import socket
from datetime import datetime, timezone
from pathlib import Path

from src.experiment_config import dataset_list

ROOT = Path(__file__).resolve().parents[3]
DAY0 = ROOT / "src/day_0"
# Network-traffic, network-security, slicing and QoS/QoE tasks, based on the
# source descriptions in src/datasets/*/README.md. Subject to supervisor review.
NETWORK_DATASETS = {
    "BoTNeTIoT-L01", "DDOS-ANL", "X-IIoTID", "IoTID20", "5G_Slicing",
    "IoT-DNL", "NSL-KDD", "RT-IoT2022", "QoS-QoE", "DeepSlice", "NSR",
    "IoT-APD", "ASNM-CDX-2009", "UNAC", "KPI-KQI",
}
ENCODERS = {
    "model_type": ("encode_model_type", "Model Type"),
    "regularization": ("encode_regularization", "Regularization"),
    "inference_complexity": ("encode_prediction_complexity", "Prediction Complexity"),
}


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, records: list[dict], columns: list[str] | None = None) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def extract_codes(path: Path) -> dict:
    """Read literal if/return mappings without executing the pipeline module."""
    functions = {node.name: node for node in ast.parse(path.read_text(encoding="utf-8")).body
                 if isinstance(node, ast.FunctionDef)}
    result = {}
    for descriptor, (function_name, _) in ENCODERS.items():
        entries = []
        for node in functions[function_name].body:
            if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
                continue
            if len(node.test.comparators) != 1 or len(node.body) != 1:
                raise ValueError(f"Unsupported mapping in {function_name}")
            label = ast.literal_eval(node.test.comparators[0])
            value = ast.literal_eval(node.body[0].value)
            entries.append({"code": value, "label": "None" if label is None else label})
        if not entries:
            raise ValueError(f"No mapping found: {function_name}")
        result[descriptor] = entries
    return result


def count_source(path: Path) -> tuple[int, list[str]]:
    import pandas as pd
    header = list(pd.read_csv(path, nrows=0).columns)
    # Match the pipeline's pandas CSV parser, including quoted multiline records
    # and skipped blank lines. Reading one column bounds memory for the 1.7 GB CSV.
    count = sum(len(chunk) for chunk in pd.read_csv(path, usecols=[0], chunksize=250_000))
    return count, header


def inventory(datasets_dir: Path, configurations=dataset_list) -> list[dict]:
    records = []
    for name, excluded, target in configurations:
        candidates = sorted((datasets_dir / name).glob("*.csv"))
        record = {"dataset": name, "domain": "telecom/network-security" if name in NETWORK_DATASETS else "other",
                  "n_rows": "", "csv_relative_path": "", "size_bytes": "", "mtime_ns": "",
                  "target": target, "n_columns": "", "status": "", "error": ""}
        try:
            if len(candidates) != 1:
                raise ValueError(f"Expected one CSV; found {len(candidates)}")
            path = candidates[0]
            before = path.stat()
            record.update(csv_relative_path=path.relative_to(datasets_dir).as_posix(),
                          size_bytes=before.st_size, mtime_ns=before.st_mtime_ns)
            print(f"Counting {name}: {before.st_size:,} bytes", flush=True)
            count, header = count_source(path)
            missing = set([target, *excluded]) - set(header)
            if missing:
                raise ValueError(f"Missing configured columns: {sorted(missing)}")
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError("Source changed during row counting")
            record.update(n_rows=count, n_columns=len(header), status="available_and_counted")
        except Exception as exc:
            record.update(status="error", error=f"{type(exc).__name__}: {exc}")
        records.append(record)
    return records


def prepare(output: Path, datasets_dir: Path, location: str) -> dict:
    import pandas as pd
    output.mkdir(parents=True, exist_ok=True)
    if (output / "inventory.json").exists():
        raise FileExistsError(f"Preserve the previous audit; choose a fresh output directory: {output}")
    meta_path = ROOT / "src/outputs/metadataset/archived/meta_dataset.csv"
    meta = pd.read_csv(meta_path)
    configured = {item[0] for item in dataset_list}
    if len(configured) != 65 or set(meta["Dataset"]) != configured:
        raise ValueError("The source configuration and the 65-dataset meta-dataset differ")
    records = inventory(datasets_dir)
    write_csv(output / "raw_data_inventory.csv", records)
    available = [record for record in records if record["status"] == "available_and_counted"]
    if len(available) == 65:
        write_csv(output / "datasets.csv", [{key: record[key] for key in ("dataset", "domain", "n_rows")}
                                         for record in records])
    source = ROOT / "src/pipeline/build_meta_dataset.py"
    mappings = extract_codes(source)
    code_rows = []
    paragraphs = ["# Day 0: descriptor code assignment", "",
                  "The three mappings are explicitly assigned by hand in `src/pipeline/build_meta_dataset.py`.",
                  "They are not generated by LabelEncoder or alphabetical sorting. The mappings below were extracted from the source AST without executing that pipeline.",
                  "Model type and regularization are nominal labels: code distances do not have a validated quantitative meaning.", ""]
    for descriptor, entries in mappings.items():
        column = ENCODERS[descriptor][1]
        observed = set(meta[column].unique())
        if observed - {entry["code"] for entry in entries}:
            raise ValueError(f"Unmapped observed values in {column}")
        paragraphs += [f"## {descriptor} (`{column}`)", "", "| Code | Label | Rows in the full meta-dataset |",
                       "|---|---|---:|"]
        for entry in entries:
            count = int((meta[column] == entry["code"]).sum())
            code_rows.append({"descriptor": descriptor, **entry, "observed_rows": count})
            paragraphs.append(f"| {entry['code']} | {entry['label']} | {count} |")
        paragraphs.append("")
    paragraphs += ["## Interpretation and scope", "",
                   "Inference complexity has three declared codes (0, 1, 2), not five. Only the actually observed codes are listed as present by the counts above.",
                   "The complexity values are the historical heuristic labels, not measured execution times. Day 0 documents them without modifying them.",
                   "The LabelEncoder elsewhere in dataset_processing.py encodes raw data columns; it does not assign these algorithm-descriptor codes.",
                   "The regularization mapping records the mechanism, not its strength: positive MLP/DNN and Ridge alpha maps to L2; positive BernoulliNB alpha maps to Laplace/Lidstone smoothing.", ""]
    (output / "descriptor_codes.md").write_text("\n".join(paragraphs), encoding="utf-8")
    write_csv(output / "descriptor_codes.csv", code_rows)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "location": location,
              "hostname": socket.gethostname(), "platform": platform.platform(), "datasets_dir": str(datasets_dir),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "slurm_node_name": os.environ.get("SLURMD_NODENAME", os.environ.get("SLURM_JOB_NODELIST")),
              "dataset_count": len(records),
              "available_count": len(available), "all_raw_datasets_available": len(available) == 65,
              "meta_dataset_sha256": sha256(meta_path), "meta_dataset_rows": len(meta),
              "nonpositive_mcc_rows": int((meta["MCC"] <= 0).sum()), "descriptor_source_sha256": sha256(source),
              "dataset_configuration_sha256": sha256(ROOT / "src/experiment_config.py"),
              "row_count_method": "pandas.read_csv(usecols=[0], chunksize=250000); full raw CSV before sample cap",
              "datasets": records}
    write_json(output / "inventory.json", report)
    (output / "raw_data_availability.md").write_text(
        f"# Raw-data availability: {location}\n\nHost: `{report['hostname']}`. Checked: {report['created_utc']}.\n\n"
        f"Available and counted: **{len(available)}/65**.\n\n"
        "Counts refer to original CSV records, before the one-million-row sampling cap and before preprocessing.\n\n"
        "A local audit does not establish availability on the Slurm server. The cluster job repeats this audit on its compute node.\n",
        encoding="utf-8")
    if len(available) != 65:
        raise RuntimeError("Some raw datasets are missing or unreadable; inspect raw_data_inventory.csv")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--datasets-dir", type=Path, default=ROOT / "src/datasets")
    parser.add_argument("--location", choices=["local", "cluster"], required=True)
    args = parser.parse_args()
    report = prepare(args.output_dir.resolve(), args.datasets_dir.resolve(), args.location)
    print(f"Raw datasets verified: {report['available_count']}/65", flush=True)


if __name__ == "__main__":
    main()
