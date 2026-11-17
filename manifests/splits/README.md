# Split manifests (Person B)

Frozen held-out-dataset rotations built by `python -m scripts.build_splits` (seed 42). Do not edit by hand,
re-split, re-stratify or filter. `<D>` is A's dataset string: `PTB-XL`, `Georgia`, `Chapman-Shaoxing`, `Ningbo`.

| File | Content |
|---|---|
| `rotation_heldout_<D>.csv.gz` | All 75,653 included records; `split` = `test` for every record of D, `train`/`val` for the other three datasets. |
| `smoke_heldout_<D>.csv.gz` | Deterministic stratified subset of that rotation: 700 train / 150 val / 150 test (Day 3 smoke test). |
| `split_meta.json` | Method, seed, label-map version/hash, upstream A pin, code hashes, file hashes, counts per split × dataset. |

Columns: `dataset, record_id, record_key, relative_header, signal_eligible, training_eligible, physical_sha256,
raw_diagnosis, patient_id, patient_identity_status, group_id, split, y_NSR, y_SB, y_STach, y_TAb`.

```python
from src.data.splits import load_split, label_columns, mask_columns
from src.data.loader import ECGDataset
rows = load_split('Ningbo', 'train').to_dict('records')   # held_out_dataset, split
ds = ECGDataset(rows, data_root=DATA_ROOT, label_columns=label_columns())
```

QA evidence: `manifests/qa/qa_summary.md` (`python -m scripts.qa_splits`).
