# Outputs

Generated experiment artifacts are stored locally under this directory and are
ignored by Git by default, except for the tracked README placeholders.

Do not commit raw ECG data, model checkpoints, prediction dumps, metric tables,
or generated figures. The repository-root `/data/` directory is also ignored.

Expected subdirectories:

- `checkpoints/`: trained model checkpoints and run-state artifacts.
- `predictions/`: per-record model outputs and identity/provenance fields.
- `metrics/`: aggregate and per-diagnosis evaluation summaries.
- `figures/`: generated plots for analysis/reporting.
- `data/`: small local data-preparation verification outputs already used by
  the ingestion pipeline; do not place raw ECG waveforms here.

Experiment artifacts should remain traceable to the run configuration,
architecture, training strategy, held-out rotation, lead condition, checkpoint,
label-map version, and split-manifest version/hash where applicable.
