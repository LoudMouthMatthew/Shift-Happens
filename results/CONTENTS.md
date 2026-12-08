# Research artifact contents

This is a curated research snapshot, not a copy of the ignored runtime `outputs/` directory. The corrected 48-page V17 report is copied byte-for-byte. The V15 evidence export contains 442/451 committed successful tasks. Four RQ1 recoveries, one RQ2 probe and four dependent RQ2 comparisons were outstanding at the November 25, 2026 export cutoff. Recovery code is not evidence of completion. The report predates V15 results.

## Report

- `doc/report/Shifts Happen Handoff_v17.pdf`: authoritative corrected V17 report.
- `doc/report/handoff_v17.tex`, `icml2021.sty` and `figures/`: editable ICML-style appendix and its referenced figures.
- `doc/report/updated_core_v17.pdf`: exact revised 32-page core. The later manuscript's full LaTeX is unavailable, so the core is preserved as PDF.
- `doc/report/README.md`, `assemble_layout.py`, `patch_core.py`, prior V16 PDF and verification records: rebuild instructions and layout history. Compile the appendix twice with `pdflatex handoff_v17.tex` from `doc/report/` and run `python assemble_layout.py` (requires PyMuPDF and NumPy).
- `doc/report/tables/` and `doc/report/update/`: historical report-ready aggregate evidence and audit scripts. Recomputing historical analyses may require the separately retained original evidence archives.

## Results

- `results/production/`, `results/replication/`, `results/augmentation/`: 58 evaluated model directories with original evaluation/configuration records. Both Chapman duplicate-lineage candidates are retained; no checkpoint was chosen using held-out performance.
- `results/rq1/` and `results/rq3/`: committed aggregate task records, attempts where present, session-level tables and handoffs.
- `results/rq2/aggregate_items/`: aggregate derivatives of 157 committed RQ2 records. Per-record `predicted` arrays are omitted; original record and result hashes, fitted probe parameters and aggregate metrics are retained. `probe_intervals.csv` contains the 683 available intervals. Derivative hashes are not original result hashes.
- `results/provenance/collection/`: original handoff paths/hashes, collection status, selected generation-pinned GCS provenance and source archive digests.
- `scripts/orchestration/analysis/`: exact supplied GPU/CPU execution notebooks and Python cells, including the CPU A targeted recovery worker.

## Storage and verification

Run `sha256sum -c results/SHA256SUMS.txt` from the repository root (or use the Python uploader's equivalent verification). `results/provenance/IMPORT_PROVENANCE.json` records the origin and transformation of imported files. `doc/report/SOURCE_ARCHIVE_SHA256SUMS.txt` is the original full source-bundle manifest and deliberately refers to some separately retained archives. The primary GCS bucket is `gs://shift-happens-514706-data/`. Large bootstrap arrays, per-record predictions, embeddings, raw waveforms, neural checkpoints and full historical export ZIPs stay outside Git. The original result records remain in GCS or their separately retained evidence archives. No new research computation, changes to report formatting, or frozen code changes were made for this import.
