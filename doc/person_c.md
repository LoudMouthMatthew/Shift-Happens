# Person C: Residual CNN

## Current status

Implemented: single residual CNN, model config, optional padding-aware pooling,
A batch adapter, a B train-smoke-manifest loader entry point, tests and a one-batch
acceptance command. **Real ECG mini-batch acceptance passed on 2026-11-09** for
two PTB-XL training records (B=1 and B=2). See [acceptance evidence](person_c_real_acceptance.md).
Shared trainer and official lead-mask integration are now complete. CPU and CUDA
engineering smoke gates have passed through the integrated training path; these
checks are still engineering validation, not accuracy evidence.

Reviewed upstream contracts: A `0757ec1`, B `5255a9c` (B includes A's implementation
from `1224d73`). A supplies 500 Hz, 10-second `[B,12,5000]` inputs with right padding.
B's v1 map has K=4 in order `y_NSR, y_SB, y_STach, y_TAb`, with no masked labels.
Always read K/order from B's map instead of hard-coding them. B's README still
requests team confirmation of the label definition before Gate 2.

All C changes stay on `feature/residual-cnn`; A/B implementations and manifests
are not copied into this branch. The integrator combines the branches. A temporary
combined source snapshot was used to run actual A/B/C API tests locally.

## 1. Model API

```python
from src.models.residual_cnn import ResidualCNN, count_trainable_parameters
model = ResidualCNN(num_classes=K)
logits = model(batch['waveform'], time_mask=batch['time_mask'])  # [B,K]
```

The original `model(waveforms)` call remains supported and treats every time
position as valid. E must pass `time_mask` for padded batches, and move both
waveform and mask to the model's device. The model returns raw logits without
sigmoid. Training uses BCEWithLogitsLoss externally; inference can apply sigmoid.
Use `model.train()` for training and `model.eval()` plus inference/no-grad mode
for validation so BatchNorm statistics are not updated by validation/test data.

Canonical channel order: I, II, III, aVR, aVL, aVF, V1-V6. Missing leads remain
zero-filled channels; E owns all official 12/6/4/3/2-lead masks. `time_mask` is a
padding mask, not a lead mask or label mask.

## 2. Setup and synthetic checks

Run from the repository root using Python 3.10+ for C-only tests:

```bash
python3 -m venv ../shift-happens-cnn-venv
source ../shift-happens-cnn-venv/bin/activate
python -m pip install -r requirements-person-c.txt
python -m pytest tests/test_residual_cnn.py tests/test_rescnn_loader_integration.py -q
python -m scripts.check_rescnn --num-classes 4
```

The integration test explicitly skips in a C-only checkout. In an integrated
A/B/C checkout it requires A/B dependencies and B's label map; it uses generated
WFDB files and a temporary fixture split, without touching committed manifests.
Use the team's Python 3.12 dependency files in the integrated environment:

```bash
python -m pip install -r configs/requirements-labels.txt -r requirements-person-c.txt
python -m pytest tests/test_residual_cnn.py tests/test_rescnn_loader_integration.py -q
```

The one-batch command is not E's trainer and does not produce experiment results.
Synthetic mode uses all-valid masks; tests separately cover padded examples.

## 3. Architecture and mask semantics

```text
[B,12,T] -> Conv1d(k=15,stride=2) / BatchNorm / LeakyReLU
         -> four residual blocks (64,128,256,256 channels)
         -> masked temporal max pooling -> dropout -> linear -> [B,K]
```

Each block contains Conv1d(k=9,stride=2), BatchNorm, LeakyReLU,
Conv1d(k=9,stride=1), BatchNorm, a residual sum and LeakyReLU. The shortcut
uses average pooling with ceil rounding and a 1x1 projection, aligning both
paths for odd and even lengths. Default minimum padded T is 64; with N blocks
it is `2*2**(N+1)`, preserving two final time positions for B=1 BatchNorm.

Reference: Nejedly et al. (2021), *Classification of ECG Using Ensemble of
Residual CNNs With Attention Mechanism*, DOI 10.22489/CinC.2021.014. Large
kernels, residual feature extraction, downsampling and max pooling are inspired
by the paper. The widths, four blocks, dropout 0.2 and exact shortcut are project
choices, not a full reproduction or tuned settings. No ensemble, attention,
lead-indicator concatenation, auxiliary output head or demographic features.

`time_mask` must be bool `[B,T]` on the same device as the waveform, with a
nonempty True prefix followed only by False right-padding. Empty masks, holes,
left padding and shape/dtype mismatches raise errors. Masked input positions are
zeroed before convolution. With total stride S (default 32), final position j
is eligible when input anchor `j*S` is valid; a valid length L therefore retains
`ceil(L/S)` feature positions. Invalid features are filled with negative infinity
before max pooling, so even negative valid features cannot lose to padded zeros.
The validation guarantees at least one eligible output position per record.

**Limits:** this masks final pooling, not internal BatchNorm statistics or the
convolutional receptive fields at the valid/padded boundary. It does not promise
identical predictions when total padded length changes. Keep A's common 5000
samples and preprocessing policy. No new trainable parameters or state_dict keys
were introduced; old checkpoints still load, but passing a mask can change
predictions on short records. Log this behavior with experiment config/version.

Default trainable count: **2,458,048 + 257*K**, or **2,459,076 at K=4**.
`configs/rescnn.yaml` remains model-only. Its `num_classes: null` is resolved
from B's mapping by the integrated command, not a request to redefine labels.

## 4. Direct A/B loader integration (raw files required)

After the integrator makes A/B modules and manifests available:

```bash
python -m scripts.check_rescnn --data-root /path/to/1.0.3/training --held-out Ningbo --batch-size 2
```

The command calls `load_split('Ningbo', 'train', smoke=True)` and A's
`ECGDataset` / `collate_ecg`. It takes the first batch deterministically, without
changing split membership or creating private preprocessing. It reads K, label
order and mask columns from B. Held-out records are never loaded for the weight
update; only the saved train rows are consumed. It verifies record-key order.
The report includes IDs, valid lengths, label order, map version and split role.
`--num-classes` is optional here; if supplied, it must agree with B's K.

In a C-only checkout this mode raises an explicit missing-integration error.
Use an exported batch instead; do not copy a private loader into C.

## 5. Exported A batch (no A/B source integration required)

A/B can save a small batch from their **saved train split** with these keys:

```python
# batch is the unmodified output of A's collate_ecg, on CPU.
# These are real loader outputs, not fabricated waveforms or labels.
export = {key: batch[key].cpu() for key in
          ('waveform', 'labels', 'time_mask', 'label_mask')}
export['record_key'] = batch['record_key']
torch.save(export, '/tmp/person_c_real_batch.pt')
```

Also provide the source rotation/train-manifest version and ordered label names.
Only load a trusted tensor export. This file format uses A's singular `waveform`
key and requires `time_mask`; the old plural `waveforms` example is superseded.

```bash
python -m scripts.check_rescnn --num-classes 4 --batch /tmp/person_c_real_batch.pt
```

The exported-file mode cannot prove waveform provenance, label meaning, physical
units or split membership from tensors alone. Review those with A/B before
calling it real-data acceptance. It verifies finite tensors, binary labels,
shape, mask semantics, finite logits/loss/gradients and a weight update. A's
optional `label_mask` must be all ones for this v1 check; future partially unknown
labels need E's masked loss. The script rejects them rather than treating them
as negative targets. It preserves record IDs in the output if supplied.

## 6. Verification and handoff

C tests cover original forward/backward and optimizer behavior, B=1/B>1,
variable K/T, raw logits, count, checkpoint loading, finite zero-channel inputs,
invalid inputs, mask validation, zero gradients in padded input positions,
unchanged outputs under padding-value perturbation, all-valid-mask parity,
and exclusion of artificially dominant padded features from max pooling.

The integration fixture uses actual A/B APIs, B's label map, short/full-length
WFDB records and a fixture train/test manifest. An absent held-out waveform
ensures the command does not read it. It checks shapes, labels, IDs, valid-time
lengths and forward/backward for batch sizes 1 and 2, plus the CLI entry point.
It is **not** a real ECG acceptance test or a rebuild of B's frozen splits.

Local integration verification uses Python 3.10, torch 2.14.1, numpy 2.2.6,
wfdb 4.3.1, pandas 2.3.3, scipy 1.15.3 and scikit-learn 1.7.2. This is a
compatibility test environment, not B's pinned Python 3.12 rebuild environment.
Do not regenerate B's scientific artifacts using these alternate versions.

No model data loading, scientific split changes, tuning, threshold selection or
held-out optimization is introduced. A owns preprocessing; B owns label/split
artifacts; E owns training, loss and lead masks. Full training, GPU behavior and
clinical performance remain unverified.

Completion:
- [x] CNN, config, synthetic tests and parameter count.
- [x] Optional `time_mask` and shared A batch keys.
- [x] B train-smoke loader entry point and generated WFDB integration checks.
- [x] Real development batch forward/backward with provenance recorded (2026-11-09).
- [x] E/Calvin trainer and official lead-mask integration.

Handoff API: `model(batch['waveform'], time_mask=batch['time_mask'])`.
