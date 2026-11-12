# Final Experimental Methodology

Frozen before production experiments. This document records choices that are
scientific design decisions rather than implementation accidents.

## 1. Outer cross-dataset rotations

Use the four committed held-out-dataset rotations exactly as frozen by Person B.
For each rotation, the held-out dataset is test-only. Training, validation,
checkpoint selection, hyperparameter selection, and F1-threshold fitting use only
the three-dataset development pool for that rotation.

No result from a dataset while it is held out may influence model or
hyperparameter selection for that rotation.

## 2. Deep-model configurations

Run the 16 proposal configurations:

- ResidualCNN and waveform Transformer;
- standard 12-lead training and structured lead-dropout training;
- four held-out-dataset rotations.

Every selected checkpoint is evaluated at the standardized 12-, 6-, 4-, 3-, and
2-lead conditions using the shared lead masks.

### Structured lead-dropout distribution

The five standardized lead configurations are sampled uniformly during
structured training:

```
12 leads: 0.20
 6 leads: 0.20
 4 leads: 0.20
 3 leads: 0.20
 2 leads: 0.20
```

This is fixed a priori rather than tuned from held-out performance.

## 3. Checkpoint selection

The primary metric is macro AUROC. For both standard and structured training,
checkpoint selection uses the same development-validation objective:

**mean validation macro AUROC across 12, 6, 4, 3, and 2 leads.**

Using one common checkpoint-selection rule avoids confounding the comparison
between training strategies. Reduced-lead validation is allowed because it is
part of the development pool; held-out/test data remain untouched.

Early stopping uses this same aggregate validation objective.

## 4. F1 threshold policy

Primary F1 reporting uses **per-lead validation thresholds**.

For each model checkpoint and each lead count, fit one threshold per diagnosis
from predictions on that rotation's development validation split at the matching
lead count. Apply those thresholds unchanged to the matching held-out/test lead
condition.

This keeps threshold fitting entirely within development data while allowing for
lead-dependent probability calibration. The existing `shared-12` evaluator
remains available only as an explicitly labeled sensitivity analysis; it is not
the primary project result.

AUROC and AUPRC are threshold-free and are unaffected by this choice.

## 5. XGBoost interpretation

The proposal states that the feature-based XGBoost baseline is run "separately
for each held-out-dataset rotation and lead configuration." The final
implementation therefore uses:

**4 held-out rotations x 5 lead configurations = 20 independently fitted XGBoost baselines.**

For lead count L in {12, 6, 4, 3, 2}:

1. apply the shared L-lead mask to every train record before feature extraction;
2. fit the fixed XGBoost recipe using only that rotation's train rows;
3. generate matching-L validation predictions;
4. fit per-diagnosis F1 thresholds from matching-L validation only;
5. evaluate the same fitted L-lead model on matching-L held-out/test features.

There is no XGBoost lead-dropout training. Each baseline is matched to one fixed
lead configuration. The five lead-specific models are stored under one
hash-linked rotation/run index for provenance.

## 6. Pilot hyperparameter budget for deep models

Hyperparameter selection is nested inside each outer rotation so a dataset does
not influence model selection in the rotation where that dataset is held out.

To isolate the effect of structured lead dropout, optimizer hyperparameters are
selected using the **standard-training** model for each architecture/rotation and
then reused unchanged for that architecture's structured-training run in the
same rotation.

Fixed pilot settings:

- optimizer: AdamW;
- batch size: 64, reduced only if the intended accelerator cannot fit it;
- weight decay: 1e-4;
- gradient clipping norm: 1.0;
- maximum epochs: 30;
- early-stopping patience: 5 epochs;
- selection/early-stopping metric: mean validation macro AUROC over all five leads.

Learning-rate candidates:

- ResidualCNN: 1e-3 and 3e-4;
- waveform Transformer: 3e-4 and 1e-4.

Thus the planned search budget is two pilot learning-rate candidates per
architecture per rotation: 2 architectures x 4 rotations x 2 candidates = 16
pilot runs. No held-out/test scores may be inspected to select among them.

After the best candidate is chosen for an architecture/rotation, that learning
rate and all fixed settings above are frozen for both standard and structured
production runs in that rotation.

If batch size 64 is infeasible on the intended accelerator, the fallback batch
size must be chosen based on memory/runtime failure only, never validation or
test performance, and recorded in the resolved run config.

## 7. Reproducibility

The project seed remains 42. Every production run must record the exact commit,
resolved configuration, split/label hashes, checkpoint hash, architecture,
training strategy, held-out rotation, seed, and threshold policy.

Scientific artifacts under `manifests/` remain frozen unless deliberately
versioned and re-audited.
