# Shift-Happens
FA26 CSCI 566 Course Project

## Final report V19 reproducibility snapshot

The December final report is supported by the [V19 reproducibility guide](doc/report/v19/REPRODUCIBILITY.md), [final report](doc/report/v19/main.pdf), [recovered training histories](results/training_history/README.md), and [historical analysis workers](scripts/orchestration/analysis/final_workers/README.md). The V19 evidence supplements the earlier November 25 V18 release without changing the frozen model training code or dataset manifests.

Current integration/experiment readiness is tracked in
[`doc/final_integration_checklist.md`](doc/final_integration_checklist.md).

## Person A: Data Ingestion and Preprocessing

Implemented shared WFDB loading with physical mV scaling, canonical 12-lead
ordering, per-lead median centering, and 10-second inputs with right-zero-padding
and valid-time masks. The data module provides `[B,12,5000]` waveform batches with
aligned record IDs/metadata and supports labels supplied by Person B.

The compressed ingestion manifest indexes all 77,333 recordings across PTB-XL,
Georgia/G12EC, Chapman-Shaoxing, and Ningbo, including raw diagnosis codes,
available patient information, and signal eligibility/exclusion status. It is not
a training split or finalized target-label manifest; raw ECGs are not included.

**Verification:** seven loader tests and eight preparation tests pass. Real-record checks across all four
datasets, including a short recording and a header/signal filename mismatch,
match the original preprocessing outputs.

**Integrity update (2026-11-07):** Ningbo `JS13118` is excluded for a header
checksum mismatch on all 12 leads. The index retains all 77,333 rows, with 75,724
signal-eligible records. Person B should carry this exclusion into saved splits.

**Current integration status (2026-11-12):** Person A/B/C/D/E/F integration is
complete on `STAG`. The shared trainer, masked loss, reduced-lead masking,
checkpointing, prediction/evaluation contracts, metrics, and XGBoost baseline are
integrated. On the exact integrated STAG head, the full local test suite passed,
all 16 real-data CPU deep-model engineering smokes passed, and the integrated
Ningbo XGBoost smoke completed with verified prediction identity/provenance.
Final methodology is frozen and the guarded deep pilot/production runner is
implemented. Production execution remains mechanically gated until development-only
pilots freeze the per-architecture/per-rotation learning rates; the committed
production-hyperparameter file remains explicitly `unfrozen` until that step is complete.

See the [Person A loader guide](src/data/README.md) for dependencies, data paths,
batch interfaces, test commands, a runnable preview example, and handoff details.
The [raw-to-manifest preparation guide](src/data/PREPARATION.md) documents the
complete generation scripts, including the three upstream CSVs. Paths are
configurable; no machine-specific dataset paths are stored in the code or outputs.

## Person B: Labels, Splits and Dataset QA

Built on top of Person A's manifest (commit `1224d73`, manifest SHA256 `b77d368b…`, pinned in
`configs/labels.json`). B adds labels, B's own exclusions and split membership. A's fields and
exclusions are reused unchanged.

**Frozen label map v1 (K = 4).** Label order is fixed and is the column order of every `[B,K]`
tensor: `y_NSR`, `y_SB`, `y_STach`, `y_TAb`. NSR uses one harmonized rule in all datasets:
SNOMED 426783006 counts only when none of SB, STach, AF or AFL is present. Without this,
PTB-XL's "sinus rhythm at any rate" coding would contradict the other three datasets. All four
labels have at least 636 positives in every dataset. Records with none of the four are all-zero
negatives. There are no label masks in v1.

**Included set: 75,653 of 77,333 records.** A excluded 1,609 records, including Ningbo
`JS13118` (header checksum mismatch), and B adopts them unchanged. B removes 71 Ningbo records
that are exact copies of Chapman-Shaoxing records. `S23074` is kept.

**Four held-out rotations.** In each rotation, every record of the held-out dataset is `test`.
The other three datasets are split into train and val (val is about 14.3%) with
`StratifiedGroupKFold`. Each record keeps the same train/val role in every rotation.
Repeat PTB-XL patients and exact-duplicate waveforms always stay in the same split.
Georgia, Chapman-Shaoxing and Ningbo have no reliable patient IDs, so those three are grouped
by record plus exact duplicates. Each rotation also has a 1,000-record smoke manifest
(700/150/150).

| Held out | train | val | test |
|---|---:|---:|---:|
| PTB-XL | 46,128 | 7,689 | 21,836 |
| Georgia | 55,991 | 9,333 | 10,329 |
| Chapman-Shaoxing | 56,074 | 9,347 | 10,232 |
| Ningbo | 36,339 | 6,058 | 33,256 |

**Verification:** all 13 QA checks pass (12 PASS, 1 informational). They cover held-out
isolation, coverage, group and duplicate leakage, label integrity, evaluability, byte-identical
rebuilds, consistency with A, and a real labeled batch through A's loader for every rotation.
26 B tests pass. Prevalence differs a lot between datasets (for example, NSR is 80% in PTB-XL
and about 18% elsewhere). The per-rotation numbers are in the QA summary; Person F needs them
for thresholds.

Decisions, assumptions and deviations are logged in [`doc/B_process.md`](doc/B_process.md).
The K = 4 label set is frozen for v1. On 2026-11-10 the project owner explicitly chose to
preserve the existing harmonized NSR values without regenerating scientific artifacts; this
project-specific rule must not be described as the official Challenge definition of NSR.

Files: `manifests/labels/` (label map, per-record labels, audit tables),
`manifests/splits/` (rotation and smoke manifests, `split_meta.json`), and
`manifests/qa/qa_summary.md` (report-ready dataset status and split evidence). Code:
`src/data/labels.py`, `src/data/splits.py`, `scripts/build_labels.py`,
`scripts/build_splits.py`, `scripts/qa_splits.py`.

```sh
python -m pip install -r configs/requirements-labels.txt     # Python 3.12; includes A's requirements
python -m pytest tests/test_labels.py tests/test_splits.py
python -m scripts.qa_splits --data-root "$ECG_DATA_ROOT"       # omit --data-root to skip the loader check
# Rebuild only when A's manifest or configs/labels.json changes (byte-identical otherwise):
python -m scripts.build_labels --data-root "$ECG_DATA_ROOT" && python -m scripts.build_splits
```

### Using B's outputs (all consumers)

```python
from torch.utils.data import DataLoader
from src.data.loader import ECGDataset, collate_ecg
from src.data.splits import load_split, load_label_map, label_columns, mask_columns

held_out = "Chapman-Shaoxing"                     # A's exact dataset string
train_rows = load_split(held_out, "train").to_dict("records")   # pass dicts, not the DataFrame
train_ds = ECGDataset(train_rows, data_root=DATA_ROOT, label_columns=label_columns())
batch = next(iter(DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_ecg)))
# batch["waveform"] [32,12,5000], batch["labels"] [32,4], batch["label_mask"] all ones in v1,
# batch["record_key"] e.g. "PTB-XL/HR00001"
K = load_label_map()["K"]                          # 4; never hard-code
# Day 3 smoke test: load_split(held_out, "train", smoke=True)
```

Rules for every consumer:
- Never create, re-shuffle, re-stratify or filter a split.
- Never re-admit an excluded record or reorder label columns.
- The held-out (`test`) rows are only for final evaluation. Do not use them for early stopping,
  checkpoint selection, threshold selection or tuning.

### Instructions for collaborators

**Person A (data pipeline).**
- The handoff items in A's loader guide are complete. K, label order and masks are confirmed
  (K = 4, no masks). A real labeled batch has been checked for every rotation (QA check 11).
- If you change `dataset_manifest.csv.gz`, tell B before merging. B's build refuses to run
  until the pin in `configs/labels.json` is reviewed and updated. B then rebuilds and bumps the
  label/split version.
- B reads these columns: `dataset`, `record_id`, `relative_header`, `raw_diagnosis`,
  `patient_id`, `patient_identity_status`, `signal_eligible`, `exclusion_reasons`,
  `physical_sha256`. Please don't rename them.
- The integration branch now preserves both A's runtime-artifact rules and B's
  `downloads/*` rule. The repository-root `/data/` directory is ignored to
  prevent accidental tracking of local raw ECG data.

**Person C (residual CNN) and Person D (waveform Transformer).**
- Output `[B,K]` logits with `K = load_label_map()["K"]` (currently 4) and no sigmoid. Output
  index `i` means `label_columns()[i]`.
- For the "real mini-batch" acceptance test, build a batch from the smoke manifest with the
  snippet above (`smoke=True`). Use the same batch for both models so the comparison is fair.
- Inputs are `[B,12,5000]` with right zero-padding. Use `batch["time_mask"]` (A) for pooling
  or attention. B does not add any model-specific preprocessing.

**Person E (training loop and lead dropout).**
- Your command takes `held_out_dataset` as one of `PTB-XL`, `Georgia`, `Chapman-Shaoxing`,
  `Ningbo`.
- Train on `load_split(D, "train")`. Do early stopping and checkpoint selection on
  `load_split(D, "val")`. Run `load_split(D, "test")` only for final evaluation at the five
  lead settings. The trainer must never split data itself.
- Write the label columns, `label_map.json` version and `split_meta.json` hashes into each
  run's saved config.
- Save held-out predictions keyed by `record_key`, with columns in `label_columns()` order,
  so F can join them back to the manifests.
- `label_mask` is all ones in v1. Still apply it in the loss (masked BCE), so a future masked
  label works without code changes.
- If you use `pos_weight`, compute it from the train split only.
- All four rotations have smoke manifests. Agree with F on which one to use for Day 3.

**Person F (metrics, XGBoost, integration and results).**
- In the results table, use A's exact dataset strings for `held_out_dataset` and the
  `label_columns()` names for `diagnosis`. Macro AUROC/AUPRC averages over these K = 4 labels.
- Join predictions to the manifests on `record_key`. A run's held-out predictions should
  contain exactly the `test` rows of `rotation_heldout_<D>.csv.gz`, each once, with no extra
  or missing keys. Labels come from the manifest, not from the prediction file.
- Choose F1 thresholds on `load_split(D, "val")` only, then apply them unchanged to `test`.
- XGBoost uses the same manifests: fit on `train`, tune on `val`, report on `test`. Fit any
  feature scaling or selection on `train` only.
- Prior shift is large: dev-pool and test prevalence per rotation and label are in
  `manifests/qa/prior_shift.csv`. For example, NSR is about 18% in the dev pool but 80% in the
  test set when PTB-XL is held out. Expect threshold-based metrics (F1) to move more than AUROC,
  and report this alongside the results.
- Every rotation × split × label currently has at least 522 positives and 522 negatives, so
  AUROC is defined everywhere on the full manifests. Smoke subsets are smaller. Keep the
  explicit single-class handling (`manifests/qa/qa_results.json` lists the evaluability check).
- For integration checks, rerun `python -m scripts.qa_splits` (isolation, counts, label
  dimensions) whenever B's manifests change. A split version change shows up as new hashes in
  `split_meta.json`.
- For the report, `manifests/qa/qa_summary.md` has the "Dataset status" and "Experimental
  split" evidence: counts after sanitization, frozen label counts, the four-rotation diagram,
  and proof that held-out data are excluded.
