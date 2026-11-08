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
and 10 seconds. Canonical order is I, II, III, aVR, aVL, aVF, V1–V6. Short signals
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
# label_columns: Person B's confirmed ordered output columns (K = 4).
# The current task needs no explicit label-mask columns.
dataset = ECGDataset(
    selected_rows,
    data_root="data/raw/challenge-2021/1.0.3/training",
    label_columns=label_columns,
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

**Status as of 2026-11-08: Person A implementation and A-to-B handoff complete.**
Person B confirmed the following in their handoff:

- K = 4, with target definitions and label order confirmed by B.
- No explicit label masks are required for the current task. The loader returns
  all-one `label_mask` tensors when label columns are provided without mask
  columns. The padding `time_mask` remains necessary and is a separate concept.
- A real labeled batch was checked for every held-out rotation in B's QA check 11.
- B built on A's manifest from commit `1224d73`, SHA-256
  `b77d368b9c4110d8dacaa2df1f94a27a913bb063983d506a13479d7d51415030`,
  including the `JS13118` exclusion, and pins it in B's `configs/labels.json`.

The manifest and its column names remain frozen. B consumes `dataset`,
`record_id`, `relative_header`, `raw_diagnosis`, `patient_id`,
`patient_identity_status`, `signal_eligible`, `exclusion_reasons`, and
`physical_sha256`. Do not rename these columns. Any later manifest change must
be communicated to B before merging so B can review/update the pin, rebuild,
and bump the label/split version.

Remaining work is shared integration: the designated integrator reviews/merges
the branches, preserving both A's runtime-artifact and B's `downloads/*`
`.gitignore` blocks, then runs the combined tests/QA. B coordinates the combined
data/label/split handoff to E. Training-loop integration is checked when E's
trainer is ready; it is not claimed complete here. A remains available for
loader-related fixes. Follow the group's branch/PR policy rather than pushing
directly to main.
