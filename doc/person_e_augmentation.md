# Person E: augmentation-aware training

This branch integrates the reviewed deterministic ECG perturbation library into
training without changing the meaning of the existing `standard` or
`structured_lead_dropout` strategies.

## Contract

Augmentation is optional and training-only. Existing commands that omit
`--augmentation-config` use the historical training path and trainer-state v1.
Validation, checkpoint selection, held-out prediction, threshold fitting, and
evaluation are never augmented.

When enabled, the per-batch order is:

1. choose the training lead configuration exactly as before (12 leads for
   `standard`; frozen structured sampling for `structured_lead_dropout`);
2. apply the official lead mask;
3. apply the configured perturbations using a dedicated CPU
   `torch.Generator`;
4. re-apply the official lead mask inside the perturbation library;
5. pass the waveform and unchanged `time_mask` to the model.

The augmentation generator is independent from Python/NumPy/global torch RNG,
the DataLoader generator, and the structured-lead generator. Its seed is
explicitly required with `--augmentation-seed` and is serialized in
`config.json`, checkpoint metadata, and the run summary.

## Reviewed mild configuration

`configs/augmentation_mild.yaml` uses only the reviewed mild/default envelope:

- gain 0.9–1.1;
- baseline wander up to 0.10 mV at 0.05–0.5 Hz;
- Gaussian noise std 0.02 mV;
- time shift up to 25 samples / 50 ms at 500 Hz;
- corruption of at most one available lead for at most 250 samples / 0.5 s.

The larger hard limits in the perturbation library are a stress envelope and
are not the initial augmentation-training configuration. Every perturbation
named in the selected config is applied once to every training example; there
is no hidden per-example application probability. A different experiment may
use a reviewed subset by supplying a different explicit config.

## Learning-rate / methodology guardrail

Augmentation mode is accepted only in `--mode production`. It therefore uses
the existing frozen per-architecture/per-holdout learning rate from
`configs/production_hparams.json`. This integration task does not retune LR,
change splits or labels, alter preprocessing, or change the evaluation policy.

Example smoke invocation:

```sh
python -m scripts.train \
  --architecture-config configs/rescnn.yaml \
  --strategy standard \
  --holdout Ningbo \
  --mode production \
  --augmentation-config configs/augmentation_mild.yaml \
  --augmentation-seed 2026 \
  --data-root /path/to/physionet/training \
  --output-dir /new/output/dir \
  --smoke
```

The same augmentation options may be combined with
`--strategy structured_lead_dropout`; augmentation is orthogonal to strategy.

## Checkpoint compatibility

The outer project checkpoint remains `format_version == 1`, preserving legacy
checkpoint readability. Trainer state behaves as follows:

- augmentation disabled: trainer-state `format_version == 1`, unchanged shape;
- augmentation enabled: trainer-state `format_version == 2` and includes
  `augmentation_generator_state`;
- v1 trainer state remains loadable when augmentation is disabled;
- an augmentation-enabled resume refuses v1 trainer state because the missing
  augmentation RNG state would make a claimed deterministic resume false;
- restoring an augmented v2 trainer state into a non-augmented trainer also
  fails loudly.

Epoch-boundary resume restores model, optimizer, global RNG, DataLoader RNG,
structured-lead RNG, and augmentation RNG before the next training epoch.

## Acceptance boundary

Synthetic/offline tests cover ordering, RNG independence, disabled-path
compatibility, trainer-state backward compatibility, config provenance, and
uninterrupted-vs-resumed equivalence for both training strategies.

Real ECG/CUDA acceptance and any actual augmentation retraining remain operator
tasks. They must use a development checkout/output directory and must not
modify the frozen production source or seed-42/43/44 artifacts.
