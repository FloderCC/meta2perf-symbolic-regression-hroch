"""Upgrade the initial two-node collector without touching experiment outputs."""
from pathlib import Path


def upgrade(path: Path) -> bool:
    source = path.read_text(encoding="utf-8")
    if 'parser.add_argument("--case-run"' not in source:
        if 'parser.add_argument("--node"' in source and 'parser.add_argument("--run-dir"' in source:
            print("The collector already supports a single node.")
            return False
        raise RuntimeError("Unknown collector version; no file was changed")
    start = source.index('    parser.add_argument("--case-run"')
    end = source.index('    output = DAY0 / "to_mario"', start)
    replacement = '''    parser.add_argument("--node", choices=["case-hpc", "tars-hpc"], default="case-hpc")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    node = args.node
    run_dir = args.run_dir or latest_run(node)
    audit, benchmark, summary = load_completed_run(run_dir, node)
    paths = {node: run_dir}
    loaded = {node: (audit, benchmark, summary)}
    first = audit
'''
    source = source[:start] + replacement + source[end:]
    source = source.replace('paths["case-hpc"]', 'paths[args.node]')
    source = source.replace("# DEAP timing on one node at a time", "# DEAP timing: one final configuration on one node")
    source = source.replace("Both nodes report the same row counts and source-file sizes.",
                            "Availability was verified on the selected single compute node.")
    source = source.replace("measured final-configuration runtime on case-hpc and tars-hpc.",
                            "measured final-configuration runtime on one selected compute node.")
    source = source.replace("verified original-data availability on both compute nodes.",
                            "verified original-data availability on the selected compute node.")
    compile(source, str(path), "exec")
    temporary = path.with_suffix(".py.tmp")
    temporary.write_text(source, encoding="utf-8", newline="\n")
    temporary.replace(path)
    print("Collector updated for a single node. Existing results preserved.")
    return True


if __name__ == "__main__":
    upgrade(Path("src/day_0/code/collect_day0.py"))
