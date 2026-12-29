# Publication and verification guide (v2.0.0)

This release preserves the completed revised experiments. No training runs,
fitted coefficients, selected configurations or predictions were changed
during release preparation.

## What is distributed

- **GitHub:** Python modules, Slurm recipes, tests, scientific protocols,
  canonical fold assignment, the derived meta-dataset, compact collected
  results, assessment tables, `CITATION.cff`, and `release/evidence_manifest.json`.
- **Full reproducibility ZIP:** the exact Git-visible source snapshot plus
  all 80 original collector outputs and six completion manifests; frozen
  study settings and inputs; the 969 original grouped source files recorded
  by the approved fallback evaluation; and the detailed prediction tables
  needed to reproduce the manuscript. The ZIP has a per-member SHA-256
  manifest in `release/archive_manifest.json`, plus a separate ZIP checksum.
- **Not distributed:** original third-party datasets, raw-record-level
  Job-4 arrays, preprocessing vocabularies and base-classifier prediction
  files, redundant intermediate task outputs, general execution logs,
  environments, cache, and internal working notes. These remain unchanged
  locally. The small set of exact grouped source files includes historical
  paths and native fitted-model files, necessary to check the original
  grouped manifest. Never deserialize a pickle from an untrusted source.

The GitHub checkout alone does not include complete per-row evidence.
The full ZIP is an independently extractable snapshot; its file paths match
those in the repository. Neither package includes every individual task
artifact required by the full private production-ledger audit. The original
collector manifests are kept byte-for-byte, including historical source
references, and may refer to non-distributed files. Verification of those
underlying task files was performed on the authors' complete local copy
before packaging; its recorded result is in `release/experiment_integrity.json`.
No additional software license is assigned by this revision. Raw dataset
access and reuse remain subject to their respective providers.

## Verify the scientific evidence

With the pinned requirements installed, from the GitHub checkout:

```bash
python tools/validate_repository.py
python tools/prepare_publication_release.py verify --scope github
```

From the extracted full reproducibility archive:

```bash
python tools/prepare_publication_release.py verify --scope full
python tools/audit_manuscript_evidence.py --output verification/numeric_audit.json
python tools/build_revision_manuscript_assets.py --output-dir verification/manuscript_assets
python -m src.analysis.model_selection.evaluate_rankings --check-inputs
```

The independent arithmetic audit reads saved predictions and recalculates
the paper's reported metrics; it does not train models or submit Slurm jobs.
The assets generator regenerates the revision tables and figures into a new
directory. Compare its `revision_values.csv` with
`release/manuscript_values.csv`. The paper's original source and asset hashes
are in `release/manuscript_assets_manifest.json`; PDF bytes may vary because
of metadata and rendering environment. The original verification reports
are provided in `release/`.

A complete computational replication requires obtaining the source datasets
from `src/datasets/*/README.md`, the production-compatible dependencies and
the compute allocations described in the linked experiment protocols.
Some tests require the local original datasets. Use new output paths for
fresh experiments; do not overwrite published evidence. The grouped evaluation
is the primary unseen-dataset structure-discovery test; fixed-structure LODO
is a conditional recalibration experiment.

## Author release checklist

1. From the local repository, run
   `python tools/prepare_publication_release.py check-git` (read-only).
   Review the Git status and staged file list before committing. Do not force-add
   ignored data. The `.gitattributes` file preserves bytes used by scientific
   SHA-256 fingerprints across operating systems; Bash scripts retain LF.
2. Build the companion ZIP outside the repository:

   ```bash
   python tools/prepare_publication_release.py package --output /path/outside/repository/meta2perf-v2.0.0-reproducibility.zip
   python tools/prepare_publication_release.py verify-zip /path/outside/repository/meta2perf-v2.0.0-reproducibility.zip
   ```

   On Windows, use an absolute Windows path. Packaging includes Git-visible
   working-tree files (tracked and non-ignored untracked) and only the
   explicitly indexed archive-only evidence. It does not write to Git or
   publish anything. If any distributed files change after packaging,
   create and verify a new ZIP before publishing.
3. Commit, push, and create the GitHub release `v2.0.0` from the exact reviewed
   source snapshot. Archive the same release on Zenodo with the full ZIP
   and its checksum, keeping code and evidence together under the actual
   version-specific persistent identifier. The GitHub-generated source ZIP
   alone does not contain the full predictions.
4. Insert the actual release reference/version-specific DOI in the manuscript
   and reviewer response where appropriate, after the archive has been
   published. No DOI or publication date is invented in this repository.

The earlier v1.0.0 tag and archived historical results remain separate.
