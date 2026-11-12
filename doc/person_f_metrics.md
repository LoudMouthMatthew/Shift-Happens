# Person F: metrics handoff

## Scope and files

- `src/evaluation/metrics.py`: rank metrics, fixed-threshold F1, and a separate
  validation threshold-fitting function.
- `tests/test_metrics.py`: known-answer, malformed-input, masking, deterministic
  threshold-search, and actual Trainer integration checks.
- This document: API, conventions, checks and integration history.

The final Person F source was frozen at `af2c046fc83214d12afed83bd8881eef79fee8e5`
and transplanted onto the current `STAG` lineage for audit. Stale Person D,
README and CI overlap from F's older branch base was not copied. This module
does not modify A/B manifests, preprocessing, either model, E's trainer, lead
masks or training settings.

## APIs

```python
from functools import partial
from src.data.splits import label_columns
from src.evaluation.metrics import compute_metrics, select_f1_thresholds

# E: pass this callback when constructing Trainer. It returns macro_auroc.
# No thresholds are optimized during checkpoint-selection validation.
metric_fn = partial(compute_metrics, label_names=label_columns())

# After selecting the checkpoint, use DEVELOPMENT VALIDATION predictions only.
# val_pred/test_pred are dictionaries returned by Trainer.predict().
# The evaluation orchestrator must verify their membership against B's manifests.
thresholds = select_f1_thresholds(
    val_pred['y_true'], val_pred['y_prob'], val_pred['label_mask'])

# Apply those cutoffs unchanged on the corresponding held-out predictions.
report = compute_metrics(
    test_pred['y_true'], test_pred['y_prob'], test_pred['label_mask'],
    thresholds=thresholds, label_names=label_columns())
```

The snippet illustrates the metric interface; manifest identity/coverage checks
and persistence must be implemented before using it for scientific evaluation.
Use manifest labels as the source of truth after joining on `record_key`, and
cross-check any labels carried by predictions. Do not infer split provenance
from the fact that an array is named `val_pred`.

Inputs are nonempty `[N,K]` NumPy arrays, nested numeric sequences or PyTorch
tensors. The optional binary `[N,K]` mask identifies observed labels. Masked
targets may contain NaN. Predictions must be finite probabilities in `[0,1]`
everywhere; logits are not accepted or automatically transformed. E's predict
method already applies sigmoid. All metric outputs are scalar Python floats.

Keys include `macro_auroc`, `macro_auprc`, `<label>/auroc`, `<label>/auprc`, and
per-label observed/positive/negative counts. Supplying scalar or `[K]` thresholds
also returns `macro_f1` and `<label>/f1`. Always use B's exact label names in
scientific results; default `label_0` etc. are only convenience names for tests.

## Explicit calculation conventions

- AUPRC is non-interpolated average precision, not trapezoidal PR-curve area.
  Record this convention in result metadata/reporting.
- For AUROC and AP, labels lacking both observed classes are NaN. Macro averages
  exclude these labels and report the denominator as `auroc_valid_classes` and
  `auprc_valid_classes`. No defined labels means NaN, not a fabricated score.
  Report differing valid-label sets when comparing smoke outputs.
- F1 uses prediction >= threshold and zero_division=0. Single-class observed
  labels are retained; fully masked labels are NaN and excluded. The denominator
  is recorded as `f1_valid_classes`.
- Per-label F1 thresholds maximize validation F1 over unique validation scores
  and the fallback (default 0.5). Ties prefer the threshold closest to fallback,
  then the larger threshold. No observed data or only one observed class uses
  fallback. This is not a learned threshold for that label; metric support counts
  expose the reason. Do not tune the fallback on held-out data.
- This pure-array API cannot prove split membership. The next evaluation stage
  must verify split provenance, save thresholds and their validation provenance,
  and apply the frozen settings to test. The project has not yet frozen whether
  lead conditions share cutoffs or use separate validation-derived cutoffs;
  agree and record that policy before generating final F1 comparisons.

## Verification

From the repository root in an environment with NumPy and scikit-learn:

```bash
python -m unittest discover -s tests -p test_metrics.py -v
```

With pytest and the existing PyTorch project dependencies available:

```bash
python -m pytest tests/test_metrics.py tests/test_training_step.py -q
```

The actual Trainer test uses both callback invocation paths (all-one and
nontrivial label masks) and all five lead conditions. It explicitly skips if
PyTorch is missing. A skipped test is not an integration pass.

Verification in the authoring runtime: 14 core tests passed; 1 actual Trainer
integration test skipped because PyTorch was unavailable. Package installation
was attempted but unavailable from the runtime's package sources. Tested with
Python 3.12.14, NumPy 2.3.5 and scikit-learn 1.8.0.
No real ECGs, model training, CUDA checks or full-repository tests were run.

## Audit history and integration state

The separate review checked score conventions, masked NaN handling, label order,
finite/shape validation, macro denominators, threshold tie behavior, input
mutation and compatibility with Trainer's positional optional-mask callback.
Threshold search was checked against brute-force F1 over randomized tied scores.
No data, split, architecture or shared-interface changes were introduced.

Those tasks were completed in later Person F stages: verified prediction joins
and persistence, long-form results, reduced-lead delta-AUROC, plots, and the
XGBoost baseline are now present. E's production training gate remains in place
until final integration, pilot methodology, and hyperparameters are frozen.

## Stage 2 update

Saved prediction verification, results tables, reduced-lead differences and
figure regeneration are now implemented; see `doc/person_f_evaluation.md`.
The Stage 1 metric implementation and tests are unchanged. The user reported
all 15 Stage 1 tests passing on their Mac, including the actual Trainer callback
test (synthetic inputs, not real ECG evaluation). The later evaluation and baseline stages added the prediction adapter, XGBoost,
and a real Ningbo-held-out XGBoost smoke. Current integration testing is tracked
on the Person F audit branch; historical stage-specific verification notes below
should not be read as the status of the final integrated head.
