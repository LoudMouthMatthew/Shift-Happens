# Person D: Waveform Transformer

## Current status

Implemented: convolution-free waveform Transformer, model config, padding-aware
attention and pooling, tests mirroring Person C's CNN tests, shared-trainer
integration test, and a one-batch acceptance command.

- [x] Model, config, synthetic tests and parameter count.
- [x] Same interface as `ResidualCNN`: `[B,12,T]` -> `[B,K]` logits, optional `time_mask`.
- [x] Runs through E's `Trainer` (standard and structured lead dropout) and predicts at 12/6/4/3/2 leads (synthetic).
- [x] Real ECG mini-batch acceptance passed on 2026-11-10 (Challenge 2021 v1.0.3 `training`):
  held-out Ningbo, B=2, train smoke records `PTB-XL/HR00091` and `PTB-XL/HR00224`,
  output `[2,4]`, loss 0.687, forward/backward/update passed. Person C's CNN passed on the
  same batch (loss 0.702). Also passed with held-out PTB-XL, B=64 (Georgia train records).
- [x] CUDA engineering smoke passed on 2026-11-11 using an NVIDIA A100-SXM4-80GB
  in Colab for both `standard` and `structured_lead_dropout` strategies on the
  validated Ningbo-held-out real-ECG subset. Both runs reported
  `checkpoint_reload = passed`, `prediction_identity_check = passed`, and
  `test_rows_loaded = 0`. Structured mode used reduced-lead pool `[6,4,3,2]`.
  PyTorch warned that memory-efficient attention backward is nondeterministic on
  this CUDA path; this gate establishes correct CUDA execution/device behavior,
  not bit-for-bit CPU/GPU reproducibility.

Branch: `feature/waveform-transformer`, based on `fix/audit-round2`. No A/B/C/E
source files were changed.

## 1. Model API

```python
from src.models.waveform_transformer import WaveformTransformer, count_trainable_parameters
model = WaveformTransformer(num_classes=K)                  # K = load_label_map()["K"]
logits = model(batch['waveform'], time_mask=batch['time_mask'])  # [B,K]
```

Identical call pattern to `ResidualCNN`. `model(waveforms)` without a mask treats
every sample as valid. The model returns raw logits (no sigmoid); training uses
E's masked BCE-with-logits loss. Output index `i` means `label_columns()[i]`.
Use `model.train()` for training and `model.eval()` + no-grad for validation/test
so dropout is off.

## 2. Architecture and token construction

```text
[B,12,T] --zero padded samples, right-pad T to a multiple of P-->
[B,12,N*P] --cut into N patches of P samples, all 12 leads per patch-->
[B,N,12*P] --Linear(12*P, d_model)-->  tokens [B,N,d_model]
           + learned position embedding [1,N,d_model]
           --> 4 x pre-LayerNorm Transformer encoder layers (8 heads, GELU FF 256)
           --> final LayerNorm --> mean over valid tokens --> dropout --> Linear --> [B,K]
```

| Setting | Default | Why |
|---|---|---|
| `patch_size` P | 50 samples | 100 ms at 500 Hz; 5000 samples -> 100 tokens |
| `d_model` | 128 | keeps the model small and realistic for one GPU |
| `num_layers` / `num_heads` | 4 / 8 | 16-dim heads |
| `ff_dim` | 256 | 2x d_model |
| `dropout` | 0.1 | standard Transformer default |
| `max_length` | 5000 | A's common input length (10 s); longer inputs raise an error |

- **Tokens.** Each token is one non-overlapping 100 ms window of all 12 leads,
  flattened lead-by-lead (lead 0 samples, then lead 1, ...) and projected with one
  linear layer. No convolution anywhere (a test checks this).
- **Positional encoding.** Learned absolute position embedding, one vector per
  patch index (100 for T=5000), initialised with truncated normal (std 0.02).
- **Pooling.** Mean of the encoder outputs over valid tokens. No CLS token.
- **Pre-LN** (`norm_first=True`) is used because it trains more stably from
  scratch without a long warm-up.

Reference: Natarajan, A. et al. (2021), *Convolution-free waveform transformers
for multi-lead ECG classification*, Computing in Cardiology. The idea taken from
the paper is the convolution-free design: raw waveform windows projected
linearly into tokens and processed only by self-attention. The exact sizes above
are project choices, not a reproduction or tuned values.

**Trainable parameters: 620,420 at K=4** (`619,904 + 129*K`). This is about
4x smaller than the residual CNN (2,459,076). Keep this in mind in the report:
the comparison is between model families at "reasonable" size, not at equal
parameter count.

## 3. Mask semantics

- **Lead masks (E).** E's `apply_lead_mask` zeroes unavailable channels before
  the model. Zeroed leads simply contribute zeros inside each token; nothing
  model-specific is needed.
- **`time_mask` (A).** Must be bool `[B,T]` on the same device as the waveform,
  a nonempty `True` prefix followed only by `False` padding (same validation as C).
  Padded samples are zeroed. A token is valid when its **first sample** is valid,
  so a valid length L keeps `ceil(L / P)` tokens (same anchor rule as C).
  Invalid tokens are excluded as attention keys (`src_key_padding_mask`) and from
  the mean pool.
- **Consequence:** unlike the CNN, the result does not depend on how much
  padding follows the signal (a test checks short vs. padded input give the same
  output). The last partly-valid token still contains some zero-padded samples.
  `time_mask` is not a lead mask and not a label mask.

## 4. Tests and commands

```bash
python -m pip install -r configs/requirements-labels.txt -r requirements-person-c.txt
python -m pytest tests/test_transformer.py -q            # 48 tests
python -m scripts.check_transformer --num-classes 4      # synthetic one-batch check
```

Real mini-batch acceptance (same smoke train batch as Person C, never reads test rows):

```bash
python -m scripts.check_transformer --data-root /path/to/1.0.3/training --held-out Ningbo --batch-size 2
python -m scripts.check_rescnn      --data-root /path/to/1.0.3/training --held-out Ningbo --batch-size 2
```

`check_transformer` reuses `load_training_batch` and `check_batch` from
`scripts/check_rescnn.py`, so both models are checked on exactly the same batch
with the same rules (finite tensors, binary labels, all-one label mask, finite
logits/loss/gradients, weights update).

Tests cover: forward/backward/update for B=1 and B>1 and several T and K, raw
logits, zeroed leads and all-zero input, eval repeatability, checkpoint
round-trip, exact parameter count from the config, invalid shapes/dtypes/configs,
`time_mask` validation, padding values and padded tokens not changing output,
the acceptance CLI, and one epoch + predictions at all five lead counts through
E's `Trainer` for both training strategies.

## 5. Known limits / for the integrator

- `scripts/real_smoke.py` and `scripts/train.py` still build `ResidualCNN` only.
  To run the real smoke with the Transformer, they need an architecture switch,
  e.g. `architecture: waveform_transformer` -> `WaveformTransformer(**config["model"], num_classes=K)`.
  Left for E/the integrator, since those files are theirs.
- Training hyperparameters (learning rate, epochs, batch size, warm-up) are E's
  config. Transformers usually want a lower learning rate than CNNs (e.g. 1e-4 to
  3e-4 with AdamW) — worth checking in the pilot run.
- Integrated architecture-aware real-data smoke passed on CPU for both standard and structured lead-dropout using the validated Ningbo-held-out subset, and CUDA engineering smoke passed for both strategies on an NVIDIA A100. Accuracy has not been evaluated and no tuning was done.
- No data loading, split changes, threshold selection or held-out data use is in
  this module.
