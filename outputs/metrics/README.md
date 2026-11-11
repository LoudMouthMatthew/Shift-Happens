# Metrics

Generated metric summaries are stored here locally and ignored by Git.

Final metric artifacts should identify, at minimum:

- architecture or baseline;
- training strategy where applicable;
- held-out dataset / rotation;
- evaluation split;
- lead count;
- diagnosis or aggregate scope;
- metric name;
- metric value;
- threshold provenance for threshold-dependent metrics;
- run/config/checkpoint identity.

Project methodology currently specifies macro AUROC as the primary metric and
per-diagnosis AUROC, AUPRC, and F1 as secondary measures. F1 thresholds must be
selected on development validation data only and fixed before held-out/test
evaluation.

Undefined per-class metric behavior must be explicit in Person F's final
implementation and must not be silently coerced into misleading numeric values.
