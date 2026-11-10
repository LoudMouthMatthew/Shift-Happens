# Person A: data ingestion and preprocessing

Local transfer from the existing validated ECG workspace, 2026-11-05. This module
owns waveforms, physical scaling, named lead order, duration/padding and ingestion
metadata. It does not own label definitions, split decisions, duplicate grouping,
models, reduced-lead masks, training or metrics. Those repository modules remain
unchanged placeholders for their assigned owners.

## Files and dependencies

- `src/data/preprocessing.py`: named-lead WFDB decoding and shared preprocessing.
- `src/data/loader.py`: `ECGDataset`, CSV/CSV.gz reading and batch collation.
- `configs/data.json`: transferred waveform policy, extracted from the prior config.
- `manifests/data/dataset_manifest.csv.gz`: full ingestion index; read directly as gzip.
- `outputs/data/index_summary.json`: counts, source hashes and provenance.
- `outputs/data/integrity_exclusions.json`: evidence for the JS13118 checksum exclusion.
- `tests/test_loader.py`: scaling, shape, determinism, metadata, batching and invalid-input checks.
- `scripts/preview_data.py`: real-batch example without training or label inference.
- `scripts/prepare_data.py`: complete raw-to-manifest preparation, with individual
  indexing, signal-audit, patient-recovery and export scripts.
- [Preparation guide](PREPARATION.md): required raw/public inputs, commands and provenance.

Use Python 3.12. `configs/requirements-data.txt` records the loader/test dependencies
from the original environment; it is not a replacement for the team's complete
training environment. All commands below run from the repository root.

```sh
python -m pip install -r configs/requirements-data.txt
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests/test_loader.py
```

Raw data are not included. Supply the path of the Challenge 2021 v1.0.3
`training` directory containing `ptb-xl/`, `georgia/`, `chapman_shaoxing/`, and
`ningbo/`. Keep all nested folders and filenames. The actual signal filename is
read from each header, including the S23074/JS23074 stem mismatch.

```sh
export ECG_DATA_ROOT="data/raw/challenge-2021/1.0.3/training"
python -m scripts.preview_data --data-root "$ECG_DATA_ROOT" --dataset Georgia
```

## Input, output and semantics

The loader requires `dataset`, `record_id`, `relative_header`, and
`signal_eligible=1`. The included index also has sample rate, sample count,
duration, original header lead names, raw diagnosis codes, patient ID/status,
validation status, exclusion reasons, quality flags and audited waveform hash.
It is a consolidated projection of the existing inspection, waveform audit and
patient metadata, not a new full-cohort audit. Recovered patient IDs are passed
through as metadata; this module neither recovers nor infers patient identity.

The fixed output is median-centered physical mV, float32 `[12,5000]`, at 500 Hz
and 10 seconds. `ECGDataset` verifies the audited physical waveform SHA-256 by
default. For repeated production-training epochs, callers may set
`verify_waveform_hash=False` only after a separate dataset-snapshot/preflight
verification; this avoids recomputing the full waveform hash on every sample load.
The run configuration must record when hash verification is disabled. Canonical order is I, II, III, aVR, aVL, aVF, V1–V6. Short signals
are right-zero-padded with a bool valid-time mask; no filtering, resampling,
variance scaling, imputation or lead masking is performed. The existing audit
accepts 5–10-second records, rejects non-finite values, wholly flat leads
(std below 1e-8 mV), and severe ADC saturation (at least 1% of any lead). Its
engineering noise flags do not claim clinical cleanliness. Hash checks detect
changes to indexed waveforms. Raw input files are never modified.

The manifest was amended on 2026-11-07 to exclude Ningbo `JS13118` for
`header_checksum_mismatch`, reducing signal-eligible records to 75,724. The
record remains indexed and the loader rejects it before file access. See
[`manifests/data/README.md`](../../manifests/data/README.md) and the integrity
evidence above. Person B must propagate this exclusion into their selected rows;
their previously prepared split files are not changed by this module. The
original 2026-11-05 transfer report records the initial manifest counts; the
current index summary and integrity validation describe the amended manifest.

With `DataLoader(..., collate_fn=collate_ecg)`, batches contain:

| Key | Type/shape |
| --- | --- |
| `waveform` | float32 `[B,12,5000]` |
| `time_mask` | bool `[B,5000]`; true only for recorded samples |
| `record_key` | list of `dataset/record_id` strings |
| `metadata` | list of metadata dictionaries in the same record order |
| `labels` | optional float32 `[B,K]`, only when label columns are explicitly provided |
| `label_mask` | optional float32 `[B,K]`, supplied mask columns or all ones for provided known labels |

Metadata includes `record_id`, `dataset_id`, relative header path, sample rate,
original duration/sample count, canonical and original lead names, patient
ID/status, raw diagnosis, validation status and quality flags. Empty patient ID
means unknown, not a distinct patient. Metadata is for traceability, not an
instruction to use demographics or identifiers as model features.

Person E and the model owners must account for `time_mask` during temporal
pooling/attention. The current batch key names are a proposed adapter contract
pending the integrator's review; change them together rather than independently.

## Consuming Person B's labels and saved partitions

`signal_eligible` only describes signal usability. It does not authorize training:
Person B must additionally select eligible records using the saved split and
label manifests, handling known-patient groups and duplicates. This loader never
creates or randomizes partitions. Do not train on the entire ingestion index.

```python
from torch.utils.data import DataLoader
from src.data.loader import ECGDataset, collate_ecg

# selected_rows: Person B's already selected training partition, joined to this
# ingestion index on (dataset, record_id). No train/val/test split happens here.
# label_columns and mask_columns: Person B's agreed ordered output columns.
dataset = ECGDataset(
    selected_rows,
    data_root="data/raw/challenge-2021/1.0.3/training",
    label_columns=label_columns,
    label_mask_columns=mask_columns,
)
batch = next(iter(DataLoader(dataset, batch_size=16, collate_fn=collate_ecg)))
# batch['waveform']: [16,12,5000]; batch['labels']: [16,K]
```

Without label columns the loader returns no label tensors. It never converts raw
codes to negative labels or silently fills missing targets with zero. If mask
columns are supplied, masked-out labels can be unknown/NaN; Person E's loss must
apply that mask. Known labels must be binary. The raw Dx field is checked against
the header; the meaning and ordering of the final targets belong to Person B.

## Transfer boundary and remaining handoff

The group repository's original `src/data/labels.py`, `manifests/labels/`,
`manifests/splits/`, model, masking, training and evaluation modules were not
changed. No old smoke scores or training checkpoints were copied into this role.
No raw ECG files, local environment or full inspection notebook was transferred.

Person A implementation and local verification are complete; the shared label/
split handoff and training-loop integration remain pending. Coordinate in this
order:

1. **A + B: confirm the data/label contract.** B confirms K, target definitions
   and column order, unknown-label/mask handling, and saved training/validation/
   held-out manifests. Join these to the ingestion index by `(dataset, record_id)`
   and confirm that the team's raw-data copy matches the indexed records.
2. **A + B: verify one real labeled batch.** Using B's selected rows and agreed
   columns, check `[B,12,5000]` waveforms, `[B,K]` labels/masks, valid-time masks,
   and matching record IDs/metadata. This can happen before E's trainer is ready.
3. **B coordinates the combined handoff to E.** Pass the agreed data/label/split
   interface to E, including the batch keys and mask semantics documented above.
   A shares this README/example with E and remains available for loader fixes.
4. **B/E + A as needed: complete integration when E's loop is ready.** Run a real
   labeled batch through E's trainer and confirm the model's K outputs follow
   B's label order and that time/label masks are handled correctly. This acceptance
   check is pending; it does not block A/B's earlier handoff work.

Follow the group's branch/PR policy when publishing. This local transfer does not
create a branch, stage files, commit or push.
