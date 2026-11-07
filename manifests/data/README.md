# Person A ingestion manifest

`dataset_manifest.csv.gz` contains 77,333 indexed records; 75,725 pass the existing
signal checks. CSV gzip compression is handled directly by `read_manifest`.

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
