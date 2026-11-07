# Person A ingestion manifest

`dataset_manifest.csv.gz` contains 77,333 indexed records; 75,724 pass the signal
checks and subsequent integrity exclusion. CSV gzip compression is handled
directly by `read_manifest`.

This is not a training cohort or train/validation/test partition. It intentionally
contains no mapped targets, split membership or duplicate grouping. Person B owns
those decisions. Join on both `dataset` and `record_id`.

`lead_names` is the original header order, delimited by `|`. Loader outputs are
reordered to canonical order. `relative_header` is relative to an explicit raw
training directory; it contains no machine-specific absolute path.

`patient_id` is dataset-scoped, passed through from existing metadata. An empty
value is unknown. `raw_diagnosis` preserves source annotation codes without
assigning target semantics. Validation status is signal usability, not independent
clinical review. Counts/provenance: `outputs/data/index_summary.json`.

On 2026-11-07, Ningbo `JS13118` was marked `signal_eligible=0`, with
`validation_status=signal_excluded` and reason `header_checksum_mismatch`.
It is readable, but all 12 leads disagree with their header checksums and have
bursts of large spikes. Fresh official downloads contain the same data. A full
77,333-record checksum scan found no other checksum mismatches. The row remains
for traceability; raw files are unchanged. Evidence is recorded in
`outputs/data/integrity_exclusions.json`. Ningbo now has 33,327 signal-eligible
records. Person B should propagate this exclusion into their own split/label
manifests before training.

The full generation workflow is included: raw header indexing, signal audit,
validated patient metadata recovery and final export. See the
[preparation guide](../../src/data/PREPARATION.md). It recreates the three upstream
CSVs rather than requiring A's old copies. Public PTB-XL references are fetched
only with an explicit download flag or supplied through a local cache.
