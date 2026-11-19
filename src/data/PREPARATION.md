# Rebuilding the Person A manifest from raw ECGs

The complete path is now included in this repository. You do not need A's old
three generated CSVs, notebook outputs, or original workspace layout.

```text
Challenge 2021 v1.0.3 raw training directory
  -> scripts/index_data.py                 -> ecg_metadata_all.csv
  -> scripts/audit_data.py                 -> signal_quality_all.csv
  -> scripts/recover_patient_metadata.py   -> patient_groups.csv
  -> scripts/generate_data_manifest.py     -> dataset_manifest.csv.gz
```

These scripts adapt the earlier header-inspection, waveform-audit, patient-ID
recovery and final join/export workflows. They do not copy the earlier models,
training, label harmonization, duplicate-grouping, or split-generation work.

## Required inputs

1. The four raw Challenge 2021 v1.0.3 folders: `ptb-xl`, `georgia`,
   `chapman_shaoxing`, and `ningbo`, including their nested `.hea`/`.mat` pairs.
   Download and retain those separately; they are not committed here.
2. Public PTB-XL **v1.0.1** source metadata plus 24 reference `.hea`/`.dat` pairs.
   The Challenge copy lacks the required patient IDs. The recovery script can
   download these public files with `--download`, or use an existing cache.
   It does not download a second complete ECG cohort.
3. Python 3.12 with `configs/requirements-data.txt` installed. SciPy is used for
   MATLAB structure checks. Downloads use Python's standard library.

The source metadata URL/version and its expected SHA-256 are pinned in
`scripts/recover_patient_metadata.py`. Downloads require internet access; offline
runs require a populated reference cache. No API tokens or private data inputs
are required.

## One-command rebuild

From the repository root, set the raw-data location for your machine. This
example uses an ignored relative directory; any supplied root path is accepted.
No raw-data/cache root is written into generated CSV/JSON provenance.

```sh
export ECG_DATA_ROOT="data/raw/challenge-2021/1.0.3/training"
python -m pip install -r configs/requirements-data.txt
python -m scripts.prepare_data \
  --data-root "$ECG_DATA_ROOT" \
  --work-dir outputs/data/rebuild \
  --workers 4 \
  --download \
  --snapshot-date 2026-11-07 \
  --verify-against manifests/data/dataset_manifest.csv.gz
```

This creates the three intermediate CSVs, demographic/reference-waveform checks,
audit summaries, regenerated manifest and its provenance in the work directory.
The default public-reference cache is `source_metadata/` inside that directory.
For an offline run with existing source files, omit `--download` and add
`--source-cache "$PTB_SOURCE_CACHE"`. The cache must contain
`ptbxl_database_1.0.1.csv` and
`original_waveform_checks/records500/...` reference pairs.

Use a **new or empty work directory** for every full run. Individual stages also
refuse to overwrite existing outputs; an interrupted run should be inspected
and rerun into a new work directory. There is no implicit resume or change to raw
records, tracked manifests, source labels or training splits. Temporary download
files are distinct from final cached files.

`--verify-against` compares the regenerated CSV content to the tracked manifest.
Matching raw data/reference files and the frozen protocol should reproduce it
byte for byte. A difference is an error to investigate, not an instruction to
overwrite the tracked manifest. Deterministic gzip uses level 9, an empty stored
filename and zero timestamp; the CSV comparison also works across compression
library differences. The generated index summary has new provenance for these
fresh intermediates, so its bytes need not equal the original historical summary.

## Individual stages

```sh
python -m scripts.index_data --data-root "$ECG_DATA_ROOT" --work-dir outputs/data/rebuild
python -m scripts.audit_data --data-root "$ECG_DATA_ROOT" --work-dir outputs/data/rebuild --workers 4
python -m scripts.recover_patient_metadata --data-root "$ECG_DATA_ROOT" --work-dir outputs/data/rebuild --download
python -m scripts.generate_data_manifest \
  --metadata outputs/data/rebuild/ecg_metadata_all.csv \
  --quality outputs/data/rebuild/signal_quality_all.csv \
  --patients outputs/data/rebuild/patient_groups.csv \
  --output outputs/data/rebuild/dataset_manifest.csv.gz \
  --summary outputs/data/rebuild/index_summary.json \
  --snapshot-date 2026-11-07
```

The final export requires exact one-to-one `(dataset, record_id)` coverage and
rejects duplicate keys, missing join rows, inconsistent source paths and invalid
eligibility/reason combinations. Raw diagnoses and unknown patient IDs are
preserved. It does not create target labels or split membership.

## Frozen decisions and checks

- Header indexing uses dataset order PTB-XL, Georgia, Chapman-Shaoxing, Ningbo,
  then sorted relative header paths; it never assumes channel positions.
- `configs/audit.json` reproduces the earlier missing-value, flat-lead, saturation
  and noise/amplitude rules. Missing sentinel `-32768` is not a voltage.
- MATLAB matrix dimensions must match the header. Digital per-lead sums modulo
  65536 must match the original header checksums. This **general rule** excludes
  `Ningbo/JS13118`; no record-specific blacklist is needed.
- Physical hashes preserve canonical lead order, physical mV, shape/sample rate
  and the earlier 1 nV quantization. They differ from SHA-256 of file bytes.
- PTB-XL ECG mapping must pass all demographic compatibility checks and 24
  deterministic original-waveform comparisons before source patient IDs are
  assigned. Age/sex validate the mapping, not patient identity. Other datasets
  retain unknown identity unless their headers explicitly provide it.
- New generation outputs use relative source paths and logical filenames/hashes.
  They contain no original machine path. Large intermediates/reference downloads
  under `outputs/data/rebuild*/` and raw files under `data/raw/` are Git-ignored.

Expected current output: **77,333 rows; 75,724 signal-eligible**. PTB-XL has 18,885
known patient groups over 21,837 original ECGs. Signal eligibility does not replace
Person B's additional label, duplicate and split decisions. Review plots and
clinical adjudication are not prerequisites for this exact-code ingestion index.

## Tests

```sh
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests/test_loader.py tests/test_data_preparation.py
```

The preparation tests use synthetic MATLAB/WFDB pairs, inject a changed sample,
exercise missing/flat/saturated signals, validate patient-mapping failure behavior,
and check strict/deterministic final exports. Full-cohort reconstruction is a
separate integration check requiring the raw data and public reference cache.
