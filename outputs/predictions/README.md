# Predictions

Generated prediction files are stored here locally and ignored by Git.

For deep-model evaluation, each prediction artifact should preserve enough
information to reconstruct the shared prediction bundle:

- `record_key` (unique per row);
- `record_id`;
- `dataset_id`;
- ordered label names;
- per-label probabilities;
- per-label target values where appropriate for the evaluation export;
- per-label observation mask;
- lead count;
- architecture;
- training strategy;
- held-out rotation;
- evaluation split;
- run/config/checkpoint identity.

Prediction rows must preserve record identity so they can be checked against the
committed split manifests. Threshold fitting must use development validation
predictions only; held-out/test predictions are evaluation-only.
