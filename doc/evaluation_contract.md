# Evaluation Integration Contract

This document defines the shared interface between model/training code and the
project's downstream evaluation implementation. It is integration scaffolding,
not the implementation of Person F's metrics or XGBoost baseline.

## Frozen project methodology

The submitted project proposal specifies:

- primary metric: macro AUROC across the selected diagnoses;
- secondary metrics: per-diagnosis AUROC, AUPRC, and F1;
- F1 thresholds are selected using development validation data only;
- those thresholds are fixed before evaluation on the held-out dataset;
- each trained deep model is evaluated at 12, 6, 4, 3, and 2 leads.

The shared contract below exists to prevent accidental changes to those
boundaries during later integration.

## Prediction bundle

`Trainer.predict(loader, lead_count=...)` returns a dictionary with:

| Field | Contract |
|---|---|
| `y_true` | torch tensor `[N,K]`; known targets are finite binary |
| `y_prob` | torch tensor `[N,K]`; finite probabilities in `[0,1]` |
| `label_mask` | torch tensor `[N,K]`; finite binary mask |
| `record_key` | one nonempty unique string per record |
| `record_id` | one entry per record |
| `dataset_id` | one entry per record |
| `lead_count` | one of `12, 6, 4, 3, 2` |

Unknown target values may be non-finite only where `label_mask == 0`.
Metric implementations must use `label_mask` rather than treating masked
targets as observed negatives.

`src/evaluation/contracts.py::validate_prediction_bundle` enforces this
representation/provenance contract. It does not compute any metric.

## Threshold fitting boundary

`validate_threshold_fit_split(split=...)` encodes only the leakage boundary:
threshold fitting is restricted to the development validation split `val`.

It intentionally does not:

- choose the F1 threshold search procedure;
- define tie-breaking;
- choose micro/macro aggregation;
- apply thresholds to probabilities;
- load held-out labels.

Those details remain part of the final evaluation implementation and must be
audited when Person F's completed handoff is available.

## Undefined per-class metrics

This integration prep intentionally does not dictate how AUROC/AUPRC/F1 should
be represented when a class is undefined on a particular masked subset (for
example, no observed positives or no observed negatives). Person F's final
implementation must make that policy explicit, test it, and ensure macro
aggregation does not silently convert undefined values into misleading scores.

## Result provenance

When experiment result serialization is implemented, each metric value should
remain traceable to at least:

- architecture;
- training strategy;
- held-out dataset / rotation;
- evaluation split;
- lead count;
- label or aggregate scope;
- metric name;
- metric value;
- threshold provenance where relevant;
- run/config/checkpoint identity.

This is a schema requirement for reproducibility, not a commitment to a
particular file format.

## Person F integration boundary

While Person F's branch is incomplete, this prep branch deliberately does not
modify:

- `src/evaluation/metrics.py`;
- `scripts/evaluate.py`;
- `src/baselines/xgboost_baseline.py`;
- Person F's branch or documentation.

When F finishes, the final handoff should be audited against this contract
rather than copied wholesale from its older branch base.

## Paired bootstrap (post-midterm extension)

`src/evaluation/bootstrap.py` reads saved held-out `test` bundles through the
same `load_predictions`/`align_predictions` path. It writes separate
`bootstrap.csv`/`bootstrap.json` files and does not change the result schema,
metrics or threshold policy above. Architecture comparisons require matching shared
run settings while allowing the frozen architecture/model and architecture-specific
learning-rate fields to differ. Strategy comparisons require matching resolved run
configuration apart from `training_strategy`. Bootstrap provenance pins its
metric/alignment implementation hashes. See `doc/bootstrap_analysis.md`.
