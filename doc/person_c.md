# Person C: Residual CNN

## Status and scope

Implemented: one waveform-only residual CNN, model config, interface tests and a
one-batch acceptance command. Real-data acceptance is **pending Person A's loader
and a preprocessed development batch with Person B's label order**. Synthetic
checks are engineering evidence, not diagnostic performance results.

The existing repository filename `src/models/residual_cnn.py` is retained instead
of adding a duplicate `model_rescnn.py`. Person E/Calvin can import:

```python
from src.models.residual_cnn import ResidualCNN, count_trainable_parameters
model = ResidualCNN(num_classes=K)  # K from B's frozen mapping
logits = model(waveforms)          # [B,12,T] -> [B,K], no sigmoid
```

## 1. Set up and verify

Run commands from the repository root. Python 3.10+ is required.
Use an environment outside the repo so dependencies are not committed:

```bash
python3 -m venv ../shift-happens-cnn-venv
source ../shift-happens-cnn-venv/bin/activate
python -m pip install -r requirements-person-c.txt
python -m pytest tests/test_residual_cnn.py -q
python -m scripts.check_rescnn --num-classes 4
```

The last command uses synthetic data; **4 is an example, not a frozen label count**.
It checks finite logits/loss/gradients and a successful optimizer update. It is
not Person E's trainer, does not select splits, and does not save experiment
results. `--length 5000` is only a synthetic example (10 seconds at 500 Hz), not
a preprocessing decision. Use `--batch-size 1` to exercise a single example.

## 2. Architecture and explicit design choices

```text
[B,12,T] -> Conv1d(k=15,stride=2) / BatchNorm / LeakyReLU
         -> four residual blocks (64,128,256,256 channels)
         -> adaptive temporal max pooling -> dropout -> linear -> [B,K]
```

Each residual block uses Conv1d(k=9,stride=2), BatchNorm, LeakyReLU,
Conv1d(k=9,stride=1), BatchNorm, then adds a shortcut and applies LeakyReLU.
The shortcut uses average pooling with ceil rounding and a 1x1 projection.
Both paths therefore agree for odd as well as even time lengths.

Reference: Nejedly et al. (2021), *Classification of ECG Using Ensemble of
Residual CNNs With Attention Mechanism*, DOI 10.22489/CinC.2021.014, Methods
and Figure 1. Large kernels (15 and 9), residual feature extraction, stride-2
downsampling and adaptive max pooling are reference-informed. The four-block
width schedule, stem width 32, dropout 0.2 and exact shortcut implementation
are our compact engineering choices, not claimed as exact paper reproduction
or tuned hyperparameters. No full ensemble, attention branch, lead-indicator
concatenation, auxiliary head, demographic features or custom challenge loss.

Default trainable parameters: **2,458,048 + 257*K**; for example K=4 gives
**2,459,076**. Changing channels changes this count. Compute the actual count
with `count_trainable_parameters(model)` after choosing the final config.

## 3. Contract and configuration

- Input: floating-point `[B,12,T]` (normally float32 matching model weights).
- Canonical order: I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6.
- Default minimum T is 64. With N residual blocks, minimum T is `2*2**(N+1)`.
  This conservative bound keeps at least two temporal values for BatchNorm
  when B=1. Each batch has a common T; different calls may use different T.
- Outputs: raw logits `[B,K]`; use `BCEWithLogitsLoss` externally. Apply sigmoid
  externally only when probabilities are needed. No softmax for this multi-label task.
- E owns all official 12/6/4/3/2-lead masks. Keep input channels at 12 and fill
  unavailable leads with zeros; do not change model input dimension.
- A owns physical scaling, filtering, normalization, duration and padding.
  This model neither assumes 8192 samples nor implements the paper's filtering.
- B owns label order, K and saved splits. No data access or splitting occurs here.
- Call `model.train()` for training; `model.eval()` for validation/inference.
  Dropout and BatchNorm behave differently in these modes. Use `torch.no_grad()`
  or `torch.inference_mode()` during inference. Validation/test must not update
  BatchNorm statistics.
- Inputs and labels must be finite. The acceptance script rejects NaN/Inf;
  forward does not sanitize invalid values. Shared pipeline must enforce this.
- Mask after preprocessing so masked channels remain zero. This is a pipeline
  agreement to confirm with A/E, not implemented by the CNN.

`configs/rescnn.yaml` is a **model-only proposed config**, not a new global
experiment schema. The null K intentionally prevents accidentally assuming the
candidate label count is final. E can merge these model options into the shared
schema when it is ready:

```python
import yaml
from src.models.residual_cnn import ResidualCNN

with open('configs/rescnn.yaml') as f:
    config = yaml.safe_load(f)
options = dict(config['model'])
options['num_classes'] = len(frozen_label_names)  # supplied by B
model = ResidualCNN(**options)
```

Save the exact model options with the checkpoint. Reconstruct with those same
options before loading its state_dict. Tests cover deterministic CPU inference
and an in-memory state_dict round trip; E still owns full checkpoint integration.

## 4. Real mini-batch acceptance (pending)

Ask A/B/E for:

1. The shared loader call and a small **training/development** batch (2-8 records).
2. Confirmed sampling rate, duration/padding policy, physical units and canonical
   lead order. Do not use held-out records for debugging or architecture selection.
3. Frozen ordered label names and K, with labels and record IDs aligned.

A teammate can export tensors from the shared loader (no private preprocessing):

```python
import torch
# waveforms: [B,12,T]; labels: [B,K], binary multi-label values.
# Save record IDs/provenance alongside the batch for review with A/B.
# These values come from the shared loader, not fabricated examples.
torch.save({'waveforms': waveforms.cpu().float(),
            'labels': labels.cpu().float()}, '/tmp/person_c_real_batch.pt')
```

Then run, substituting the actual label count:

```bash
python -m scripts.check_rescnn --num-classes K --batch /tmp/person_c_real_batch.pt
```

`K` above is a placeholder to replace with a number. This command checks numerical
compatibility, label range/shape, forward/backward and a weight update. It cannot
prove lead order, physical units, record alignment or split isolation from tensor
values alone. Confirm those with A/B and log batch provenance separately. A supplied
file is not automatically proof of real data. The file-input test uses synthetic
fixtures and does not satisfy the real-data gate.

## 5. Tests and audit

Tests cover B=1 and B>1, configurable K, lengths 64/65/5000/5001, all parameter
gradients, optimizer updates, exact raw logits, zero-channel/all-zero robustness,
parameter count, custom widths, invalid config/shape/dtype, repeatable evaluation,
checkpoint round trip, and the acceptance script including NaN/Inf guard behavior
(NaN fixtures), incorrect label dimensions and nonbinary targets.

Audit: model contains no data loading, dataset-specific paths, split generation,
label selection, threshold tuning, or held-out access. The zero-channel unit test
only checks compatibility; it does not validate E's official lead definitions.
Global max pooling does not explicitly ignore padded regions, so padding policy
must stay consistent across datasets and both architectures. No GPU performance,
real-data accuracy, full epoch, official masking integration or full end-to-end
pipeline has been validated by the synthetic tests.

## 6. Handoff to E / Calvin / F

Files: `src/models/residual_cnn.py`, `configs/rescnn.yaml`,
`tests/test_residual_cnn.py`, `scripts/check_rescnn.py`,
`requirements-person-c.txt`, this guide, and its link in the root README.

Suggested handoff message (send after confirming the current test results):

> Person C's single residual CNN is implemented with configurable K and the
> [B,12,T] -> [B,K] raw-logit contract. See doc/person_c.md for import/config,
> parameter count, tests and a one-batch check. Synthetic interface checks pass;
> real-data acceptance is pending A's preprocessed development batch and B's
> frozen label mapping. Please confirm trainer/config integration details.

Completion checklist:

- [x] Single residual CNN and compact config.
- [x] Synthetic forward/backward, optimizer, interface and checkpoint checks.
- [x] Parameter counting, usage example and scope audit.
- [ ] A/B preprocessing and label contract confirmed on real development records.
- [ ] Real mini-batch forward/backward acceptance passes and provenance recorded.
- [ ] E/Calvin integrates trainer and official lead masks; F checks full pipeline.

Do not mark Person C fully accepted until the real mini-batch gate passes.
