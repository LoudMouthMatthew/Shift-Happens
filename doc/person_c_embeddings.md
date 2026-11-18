# Person C: frozen model embedding interface

Branch: `feature/embedding-interface`; base `465d3e1`; PR target: `STAG`.

The study compares reduced-lead robustness under cross-dataset shift. This
extension lets Person D probe source identifiability in frozen representations;
source identifiability is not proof of individual-record memorization.

## Public API

`src.models.embeddings.extract_embeddings(model, batches, *, lead_count)` accepts
both existing waveform models, already loaded with a selected checkpoint and
placed in `eval()` mode. All submodules must be in eval mode. The caller supplies
an iterable of A's collated batches (`waveform`, `time_mask`, `record_key`).
Labels and metadata are not passed to the model. Inputs are copied to the model
device without dtype conversion. Supply original full-lead inputs: zeroed leads
cannot be recovered by requesting a larger lead condition.

The function applies the existing official lead mask, runs with inference mode,
and returns an `EmbeddingResult` containing:

- `embeddings`: finite CPU tensor `[N,D]`, usable by a trainable downstream probe.
- `record_keys`: tuple of dataset-qualified keys, in loader/row iteration order.
- `lead_count`, `lead_names`: the applied official condition.
- `representation`: `pooled_pre_dropout_v1`.

Duplicate or malformed keys, empty loaders, unsupported leads, nonfinite inputs,
and training-mode models fail explicitly. Keys must come from the manifest-backed
loader; the extractor checks uniqueness/format but cannot authenticate a caller's
ID-to-waveform association. It does not sort, shuffle, select splits, or fit
anything. It accumulates the output in RAM; callers should budget `N * D` values.

## Representation and compatibility

Both models expose `forward_features(waveforms, time_mask=None)`:

- ResCNN: masked adaptive max pooling output, before classifier dropout;
  default dimension 256 (last configured block channel count).
- Transformer: masked mean of encoder outputs including final LayerNorm, before
  classifier dropout; default dimension 128 (`d_model`).

Dimensions need not match across architectures. No projection, normalization,
parameters or state-dict keys were added. `forward` still applies the same dropout
and classifier to these features. Mask semantics and all architecture dimensions,
training/loss, labels/splits, lead definitions, thresholds and checkpoint formats
are unchanged. `forward_features` itself follows the model's training mode;
only `extract_embeddings` enforces evaluation-only use. Same-input determinism
is tested on CPU; cross-device/kernel bitwise equivalence is not promised.

## Synthetic example

```python
import torch
from src.models.residual_cnn import ResidualCNN
from src.models.embeddings import extract_embeddings

model = ResidualCNN(num_classes=4).eval()
batch = {
    "waveform": torch.randn(2, 12, 5000),
    "time_mask": torch.ones(2, 5000, dtype=torch.bool),
    "record_key": ["synthetic/001", "synthetic/002"],
}
result = extract_embeddings(model, [batch], lead_count=2)
assert result.embeddings.shape == (2, 256)
assert result.record_keys == tuple(batch["record_key"])
```

## Person D / operator handoff

Load an existing checkpoint with the existing loader, call `eval()`, then use the
public API. Persist checkpoint hash, source commit, architecture/config, held-out
rotation and manifest identity alongside the result. This API does not infer or
validate checkpoint provenance. Keep source labels separate from representation
generation. Person D owns leakage-safe probe splits and baselines; no test-set
metrics should tune the frozen model or probe.

Real ECG and production-checkpoint execution remain operator-side checks. No raw
data, production artifacts, or attached result spreadsheets are added to Git.
The supplied follow-up packet reports 16/16 seed-42 runs complete; older report
cutoffs differ and are not treated as live training status.

## Validation

Run `python -m pytest -q --disable-socket tests` in the repository's Python 3.12
environment. Targeted coverage is in `tests/test_embeddings.py` plus existing
model, training, checkpoint and resume tests. New coverage includes both models,
all five lead settings, ordering, duplicate IDs, padding, eval determinism,
unchanged model/input state, logits reconstruction and checkpoint roundtrip.

Additional compatibility check: loaded the unchanged model source from base
`465d3e1`, strictly loaded its state dict into each updated default model, and
compared logits with `rtol=0, atol=0` on `[2,12,5000]` with and without a
valid-prefix mask. Both architectures passed. This is a synthetic legacy-code
comparison, not validation of downloaded production checkpoints.

Local environment note: macOS XGBoost may need `DYLD_FALLBACK_LIBRARY_PATH` set to
an existing OpenMP library directory. The isolated test environment used the
`torch/lib` directory containing `libomp.dylib`; no baseline code was changed.
The committed CI already runs the complete offline suite on Linux/Python 3.12.

Validation on 2026-11-17 (Python 3.12, repository-pinned model/data dependencies):
- Full offline suite: **286 passed, 33 subtests passed** (66 dependency/existing
  warnings), including **19 new embedding tests**.
- `python -m scripts.qa_splits --skip-rebuild`: PASS; rebuild and raw-data loader
  checks intentionally skipped by this read-only command.
- Compilation and `git diff --check`: PASS.
- No real-data/production-checkpoint extraction performed in this task.
