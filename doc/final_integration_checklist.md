# Final Integration and Experiment Readiness Checklist

This checklist is the project handoff gate from integrated code to production
experiments. It separates repository-verifiable work from real-data/GPU work so
that expensive runs happen only after the methodology and interfaces are frozen.

## A. Repository / GitHub gates

### Team handoffs
- [x] Person A data ingestion/preprocessing integrated and audited.
- [x] Person B labels/splits/QA integrated and audited.
- [x] Person C residual CNN integrated and audited.
- [x] Person D waveform Transformer integrated and audited.
- [x] Person E shared trainer/loss/lead masking/checkpointing integrated and audited.
- [x] Person F final metrics/XGBoost/evaluation handoff complete.
- [x] Person F final branch SHA frozen before integration (`af2c046fc83214d12afed83bd8881eef79fee8e5`).
- [x] Person F work transplanted onto current STAG rather than merging its stale base wholesale.

### Evaluation methodology
- [x] Shared prediction-bundle contract exists and is enforced by Trainer.predict.
- [x] Label masks survive prediction/evaluation boundaries.
- [x] F1 threshold fitting is restricted to development validation data.
- [x] Final metric implementation defines AUROC, AUPRC, F1, and macro aggregation precisely.
- [x] Undefined/single-class per-label metric behavior is explicit and tested.
- [x] F1 threshold search/tie-breaking behavior is explicit and tested.
- [x] Held-out/test evaluation uses per-lead validation-derived F1 thresholds as the primary policy; shared-12 is sensitivity-only.
- [x] XGBoost methodology frozen to 20 lead-specific fits (4 rotations x 5 lead counts), with matching-lead train/val/test features.

### Experiment configuration
- [x] Canonical 16 deep-training configurations are enumerated.
- [ ] Production hyperparameters frozen separately for ResidualCNN and WaveformTransformer.
- [x] Structured lead-dropout probabilities frozen uniformly at 0.20 for each of 12/6/4/3/2 leads.
- [x] Checkpoint/early-stopping monitor frozen to mean validation macro AUROC across 12/6/4/3/2 leads for both deep strategies.
- [x] Optimizer, batch size, weight decay, gradient clipping, epochs, and patience frozen; learning rate intentionally remains per-architecture/rotation pilot-selected.
- [ ] Pilot decisions documented without consulting held-out/test performance.
- [x] `scripts/train.py` implements pilot/production orchestration with production mechanically locked by `configs/production_hparams.json` until pilot-selected learning rates are committed as frozen.

### Provenance / outputs
- [x] Repository-root /data/ ignored by Git.
- [x] Checkpoint, prediction, metric, and figure output contracts documented.
- [x] Deep-run checkpoint/config path records architecture, strategy, held-out rotation, exact Git commit, manifest/label hashes, five-lead selection objective, and run mode.
- [x] Prediction artifacts preserve `record_key`, `record_id`, `dataset_id`, and ordered label probabilities/masks.
- [x] Metric artifacts preserve architecture/baseline, strategy, rotation, split, lead count, metric scope/name/value, and threshold provenance.
- [ ] Experiment outputs are generated locally and not committed except intentionally small report artifacts.

### Frozen scientific artifacts
- [x] Label-map v1 preserved.
- [x] Split manifests preserved.
- [x] Data/label/QA/split manifest subtrees protected from incidental integration edits.
- [ ] Final pre-experiment diff confirms no scientific artifact changed unintentionally.
- [ ] Any deliberate future artifact change requires explicit version bump/rebuild/re-audit.

### CI / integration
- [x] Current A/B/C/D/E and evaluation-contract CI passes.
- [x] Final Person F integration CI passed on exact pre-merge head `d0ff8dad62e3467323cf0d9a4b2c60a6ef8b4111`; post-merge STAG CI also passed.
- [ ] Final STAG integration branch is 0 commits behind before merge.
- [ ] Final changed-file diff is recursively reviewed.
- [ ] Main remains untouched until the team explicitly decides STAG is release-ready.

## B. Deferred real-data / GPU gates

Do not perform these until all repository gates above that affect methodology or
execution have been frozen.

### Real-data engineering smoke
- [x] ResidualCNN standard/structured CPU engineering smoke passed during integration.
- [x] WaveformTransformer standard/structured CPU engineering smoke passed during integration.
- [x] Final integrated F metric path consumes verified validation/test prediction bundles successfully in the Ningbo real-data smoke.
- [x] Real-data XGBoost smoke uses frozen saved memberships: fit uses train only; threshold selection uses validation only; held-out test is evaluation-only.
- [x] Deep-model real smokes load zero test rows; XGBoost fit/threshold logic excludes held-out/test from fitting and threshold selection.
- [ ] Re-run CNN/Transformer real-data smoke: **required now** because the guarded production-orchestration PR extends the shared Trainer checkpoint-selection execution path.

Historical note: CNN and Transformer CPU/CUDA engineering gates already passed.
Do not repeat expensive runs merely for ceremony; repeat them only when a later
change can plausibly invalidate the previously verified execution path.

### CUDA / accelerator
- [ ] Final integrated deep-training smoke passes on the intended Colab CUDA environment.
- [ ] Checkpoint reload passes.
- [ ] Prediction identity passes.
- [ ] Structured training actually samples reduced-lead conditions.
- [ ] CUDA warnings/limitations are recorded; no unsupported bit-for-bit determinism claim is made.

### Pilot hyperparameter stage
- [ ] Pilots use development train/val only.
- [x] Pilot search budget is defined in advance in `doc/final_methodology.md`: two learning-rate candidates per architecture/rotation, standard-training pilots only.
- [x] Pilot protocol forbids held-out/test labels or metrics for model/hyperparameter decisions.
- [ ] Final hyperparameters are frozen before production rotations.

### Production experiments
- [ ] Run all 16 canonical deep-model configurations.
- [ ] Run the XGBoost baseline for each required held-out rotation / lead condition.
- [ ] Save checkpoints, validation predictions, held-out predictions, metrics, and run metadata.
- [ ] Evaluate each trained deep model at 12/6/4/3/2 leads.
- [ ] Apply validation-fitted F1 thresholds unchanged to held-out/test.
- [ ] Compute macro AUROC and per-diagnosis AUROC/AUPRC/F1 according to the frozen metric implementation.
- [ ] Compare each reduced-lead condition with its 12-lead counterpart.
- [ ] Preserve negative results and failed/aborted run metadata rather than silently discarding them.

### Final scientific verification
- [ ] Reconcile report claims against code and saved results.
- [ ] Check all tables/figures against source metric files.
- [ ] Verify all held-out rotations are represented exactly once per intended experiment.
- [ ] Confirm no duplicate/missing prediction record keys.
- [ ] Confirm result counts match committed split manifests.
- [ ] Document limitations, including NSR harmonization and any CUDA nondeterminism warnings.
- [ ] Archive exact commit/config identifiers used for final reported results.


## C. Verified post-integration baseline (2026-11-12)

These checks were completed on integrated `STAG` commit
`b86427aeafd2bb78ab0b2b470778cd88fbe65838` before final-glue refinement:

- Local full suite: 239 passed, 33 subtests passed.
- Frozen split/data QA: all substantive checks passed; running
  `scripts.qa_splits --skip-rebuild` exposed a write-side-effect that is fixed
  on the refinement branch by making that mode read-only.
- Real CPU engineering matrix: all 16 combinations of two deep architectures,
  two training strategies, and four held-out datasets passed checkpoint reload,
  prediction identity, and zero-test-row loading.
- Integrated Ningbo XGBoost smoke: real feature extraction, train-only fitting,
  model reload, ten prediction bundles, identity/provenance, and evaluation all
  passed under the pre-freeze 12-lead-trained engineering design. Those scores
  remain historical engineering evidence only. Final production instead uses
  lead-specific fits and per-lead F1 thresholds as frozen in
  `doc/final_methodology.md`.
- Repository tracked state was clean after verification. Frozen scientific
  artifacts were restored unchanged after discovering the QA write-side-effect.


## D. Frozen methodology

The authoritative final experiment choices are recorded in
`doc/final_methodology.md`. They were frozen before production runs and before
using held-out/test results for model-selection decisions.


## E. Guarded deep orchestration

The deep runner now separates pilot and production behavior in code:

- pilot mode is standard-training only, accepts only the predeclared learning-rate
  candidates, and never loads the held-out/test split;
- checkpoint selection/early stopping uses mean validation macro AUROC over
  12/6/4/3/2 leads;
- production mode cannot accept an ad-hoc CLI learning rate and refuses to run
  while `configs/production_hparams.json` is marked `unfrozen`;
- production constructs the held-out/test dataset only after the selected
  development checkpoint is restored, then emits five validation + five test
  prediction bundles and runs the frozen per-lead threshold evaluator;
- CI regression tests enforce the pilot no-test invariant and production
  test-after-selection ordering.

Real-data and CUDA verification of this new orchestration remains required before
development-only pilots begin.
