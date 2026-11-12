# Person F: saved predictions, verified results and robustness figures

This stage completes the saved-prediction evaluation path. It does not implement
XGBoost, run real ECG inference, open E's production training gate, or establish
that full training/pilot experiments have been completed.

## Files and installation

- `src/evaluation/results.py`: safe prediction persistence, exact manifest joins,
  provenance, validation thresholds, long-form results.
- `src/evaluation/robustness.py`: signed AUROC change relative to 12 leads.
- `src/evaluation/plots.py`: AUROC versus available leads from result rows.
- `scripts/evaluate.py`: evaluate ten prediction files or regenerate the figure.
- `tests/test_evaluation.py`: known answers, shuffled alignment, rejection and CLI
  checks, plus an actual Trainer.predict adapter test when PyTorch is available.
- Handoff documentation; Stage 1 metrics and tests are preserved.

The final implementation is integrated through the controlled Person F audit
branch rather than by extracting a patch or merging F's stale branch wholesale.
Dependencies are the existing NumPy/pandas/scikit-learn environment, plus
matplotlib for figures. If matplotlib is missing, install it in that environment:
`python -m pip install matplotlib`. Tests use unittest, not pytest.

Run separately from the repository root:

```bash
python -m unittest discover -s tests -p test_evaluation.py -v
python -m unittest discover -s tests -p test_metrics.py -v
```

## E-to-F adapter (no Trainer changes)

After E reloads the validation-selected checkpoint, use the SAME checkpoint for
both validation and held-out inference at all five lead counts. Evaluation
loaders must cover B's complete corresponding val/test split, without shuffled
record loss or drop_last=True. Prediction order may differ; alignment uses IDs.
Use B's smoke files only for a smoke experiment; otherwise use full rotations.

```python
from src.evaluation.results import experiment_metadata, save_predictions
from src.masking.lead_masks import DEFAULT_LEAD_CONFIGURATIONS

# Example metadata ONLY; substitute the run's actual paths/settings.
# Config must be the resolved run config, including frozen training settings.
meta = experiment_metadata(
    architecture='rescnn',  # or 'waveform_transformer'; residual_cnn -> rescnn
    training_strategy='standard',  # or 'structured_lead_dropout'
    held_out_dataset='Ningbo', seed=42, smoke=True,
    checkpoint='outputs/my_run/best.pt', config='outputs/my_run/config.yaml')

# trainer must already hold that checkpoint's weights.
for split, loader in [('val', validation_loader), ('test', heldout_loader)]:
    for count in DEFAULT_LEAD_CONFIGURATIONS:
        prediction = trainer.predict(loader, lead_count=count)
        save_predictions(
            f'outputs/my_run/predictions/{split}_{count}.npz', prediction,
            split=split, experiment=meta)
```

This is an integration snippet for E's existing orchestration, not a standalone
training script. This stage supplies neither a new model builder nor new splits.
Checkpoint/config hashes are supplied provenance: the adapter cannot prove that
trainer weights match the named file or that model selection avoided held-out
data. E remains responsible for correct reload, config and training history.
NPZ files contain record keys, probabilities, carried labels/masks and explicit
label order/run/split metadata. Files use numeric/Unicode arrays and are loaded
with allow_pickle=False. Missing IDs are errors. Existing NPZs are not overwritten.

## Run evaluation

The threshold policy is intentionally required. The team has not yet frozen it:

- `shared-12`: fit each diagnosis cutoff on 12-lead DEVELOPMENT VALIDATION
  predictions, then freeze it across all held-out lead conditions.
- `per-lead`: fit a cutoff per diagnosis per lead condition on the corresponding
  DEVELOPMENT VALIDATION predictions; freeze each for held-out evaluation.

Agree on the policy before final experiments. Do not choose the policy after
inspecting test scores. No default or test-time fitting is hidden in the code.
For illustration only, using shared-12:

```bash
python -m scripts.evaluate \
  --predictions outputs/my_run/predictions/*.npz \
  --output-dir outputs/my_run/evaluation_shared12 \
  --threshold-policy shared-12
```

The output directory must not already exist. All ten files must have identical
architecture, strategy, held-out dataset, seed, smoke flag, checkpoint hash and
resolved config. Duplicate split/lead pairs and mixed experiments fail.

The evaluator reads B's frozen label map and appropriate rotation via B's API,
checks held-out and group/hash isolation, and requires EXACT val/test coverage.
Every score row is joined to the manifest by record_key. Manifest labels/masks
are authoritative; mismatched carried labels or masks fail rather than being
silently replaced. No resplitting or subset filtering occurs. Current production
B masks are all observed. Future explicit m_* masks follow B's ordered API.

## Outputs and conventions

- `results.csv`: architecture, training_strategy, held_out_dataset, lead_count,
  diagnosis, metric, value, seed. diagnosis='macro' denotes an aggregate.
- Rows include AUROC/AP/F1, per-label support, macro valid-class denominators,
  and delta_auroc for macro/per-label AUROC.
- `delta_auroc = AUROC(current leads) - AUROC(12 leads)`; negative means worse.
  Macro differences use the same observed labels/records across all five leads.
- AUPRC is non-interpolated average precision. Rank metrics lacking both classes
  remain NaN; CSV uses `nan`. No fabricated zero scores are substituted.
- `evaluation.json`: config text/hash, checkpoint hash, label-map and split-file
  hashes, prediction hashes, label order, thresholds/policy, validation support
  and fallback flags, test support and exact validation/test counts.
- `auroc_vs_leads.png`: macro AUROC, labeled Smoke subset or Full frozen split.
  Undefined metrics remain gaps; no smoothing or interpolation of missing data.

Regenerate the figure without inference or training:

```bash
python -m scripts.evaluate --plot-only outputs/my_run/evaluation_shared12
```

Each results directory represents one experiment/policy/coverage level. Do not
concatenate smoke and full tables or multiple policies into an unlabeled report.
The integrated CSV schema is self-describing for core provenance: architecture,
training strategy, held-out dataset, evaluation split, lead count, diagnosis,
metric, value, seed, threshold policy/source, checkpoint hash, and config hash.
Retain the adjacent JSON provenance as well; it contains label/split/prediction
hashes, thresholds, support counts, and the full experiment metadata. plot_results accepts rows from multiple
architectures/strategies/seeds for ONE held-out dataset, but callers must verify
matching scope/policy before comparisons. It does not pool seeds or rotations.

## Verification, audit and limits

Authoring runtime: 13 new tests passed; 1 new actual Trainer.predict adapter test
skipped because PyTorch is unavailable. Stage 1 regression: 14 passed, 1 Trainer
callback test skipped. Thus 27 passed and 2 skipped in this runtime. The user
previously reported all 15 Stage 1 tests passing on their Mac, including its
Trainer callback integration; that does not verify this new adapter yet.

Tests use B's real frozen membership/labels with SYNTHETIC probabilities, never
raw ECGs. They check all eight frozen smoke/full rotation files read-only,
known scores and delta signs, reordered IDs, missing/duplicate/train IDs, label
and mask mismatch, nonfinite/out-of-range scores, mixed experiment provenance,
validation-only threshold fitting, explicit policies, safe NPZ reads, overwrite
refusal, deterministic table output and CLI figure regeneration.

The separate audit checked split leakage, class/mask dimensions, scientific
conventions, undefined cases, provenance, archive safety and accidental changes
outside F. Shared training/model/mask/data artifacts remain byte-for-byte intact.
No real ECG inference, real model performance, GPU check, full training gate or
full-repository test pass is claimed. Run both unittest commands on the Mac;
resolve any skipped Trainer tests before declaring adapter integration verified.

XGBoost features/baseline were completed in the later F stage. Remaining work
after code integration is the deferred real-data path: deep-model checkpoint
inference through this adapter, pilot/final experiment execution, and report
comparisons. Any later shared-code change that touches prediction or evaluation
must re-run the relevant engineering smoke gates.

## Mac verification update

All 14 evaluation tests passed twice, including the actual Trainer prediction
adapter, with OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1,
and VECLIB_MAXIMUM_THREADS=1. All 15 metrics tests also previously passed.
Without thread limits, the evaluation suite encountered segmentation faults.
The workaround is repeatable; the underlying cause remains unconfirmed.
These checks used synthetic predictions. Real ECG evaluation remains pending.
