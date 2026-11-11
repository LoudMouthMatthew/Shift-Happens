# Checkpoints

Generated model checkpoints are stored here locally and ignored by Git.

Each production checkpoint should be traceable to:

- architecture;
- training strategy;
- held-out dataset / rotation;
- run/config identifier;
- epoch and monitored validation metric;
- label-map version and ordered labels;
- split-manifest identity/hash;
- optimizer/trainer state needed for reproducibility.

Held-out/test metrics must not be used for checkpoint selection.
