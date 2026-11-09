# Person C real ECG mini-batch acceptance - 2026-11-09

**PASS:** A's actual loader and B's saved training rows feed C's residual CNN,
with finite forward/backward, optimizer updates and state_dict reload parity.
This is a numerical integration check, not a diagnostic performance evaluation.

## Provenance

- C model/script commit: `dd57c8c716c73a5f7d9974ad28c3a726c9a46b01`.
- A reviewed branch: `0757ec177678d040ffb6e4551782791852de8d66`.
- B integrated snapshot: `5255a9c1521d994420e1b8ec7d19c1a07c699290`, including A's
  loader from `1224d73`. A's later handoff changes were documentation only.
- Source: team's Google Drive `training/ptb-xl/g1/` folder. Read/download only;
  no Drive file, folder or sharing mutations.
- Records: `PTB-XL/HR00659`, `PTB-XL/HR00711`, each `.hea` plus `.mat`.
- Membership: existing **train** rows in `smoke_heldout_Ningbo.csv.gz`. No held-out
  records were used. Two available records were selected for a batch; membership
  and committed manifests were not modified or regenerated.
- Smoke manifest SHA256:
  `4333b6ff81df353e164ce1ae15478bf2c0263608d03bca5bed3364abad66aa21`.
- B label map v1, K=4, order `y_NSR, y_SB, y_STach, y_TAb`.
- Actual A `ECGDataset` and `collate_ecg` performed physical loading, canonical
  lead ordering, preprocessing and physical waveform hash verification against
  the selected manifest rows. Labels and record IDs matched manifest order.
- Raw ECG, exported tensors and local JSON evidence are stored **outside this
  repository**, not committed. Four source files total 241,576 bytes.

## Results

Seed 42, CPU, Python 3.10.4 / torch 2.14.1. Fresh model per batch-size check.
Both records are 500 Hz, 5000 valid samples, so time masks are all True.

| Batch size | Input | Logits | BCE loss before step | Forward/backward/update | State reload parity |
|---|---|---|---|---|---|
| 1 | [1,12,5000] | [1,4] | 0.4595878720 | PASS | PASS |
| 2 | [2,12,5000] | [2,4] | 0.8005205989 | PASS | PASS |

All parameter gradients and logits were finite. Classifier weights changed after
one Adam step. Reloading the updated state_dict into a fresh model reproduced
inference outputs exactly on CPU. The 2.46M-parameter model is not trained to
convergence; these losses do not measure clinical usefulness.

## Reproduce with the local exported batch

The export contains `waveform`, `labels`, `time_mask`, `label_mask` and
`record_key` from A's actual batch. In C's checkout:

```bash
python -m scripts.check_rescnn --num-classes 4 --batch /path/to/real_training_batch.pt
```

For a fresh download, use the same two existing train rows from B's Ningbo
smoke manifest, preserving `ptb-xl/g1/` under the data root. Build `ECGDataset`
from those rows with `label_columns()` and `mask_columns()`, and pass the output
of `collate_ecg` to `check_batch`. The general `--data-root` command selects the
first train rows instead, so these four files alone are not enough for that
particular command. Never replace or rewrite the full manifest to change this.

## Remaining scope

- E/Calvin's full trainer and official lead-mask integration.
- Real short-record/padding coverage and other source datasets; these two records
  only exercise PTB-XL full-length input. Padding behavior has synthetic coverage.
- GPU validation, full epochs and accuracy/robustness experiments.

A/B/C were combined in a temporary source snapshot for this check, not merged
into main or C's branch. Only this report and the C status guide are changed.
