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
- [ ] Person F final metrics/XGBoost/evaluation handoff complete.
- [ ] Person F final branch SHA frozen before integration.
- [ ] Person F work transplanted onto current STAG rather than merging its stale base wholesale.

### Evaluation methodology
- [x] Shared prediction-bundle contract exists and is enforced by Trainer.predict.
- [x] Label masks survive prediction/evaluation boundaries.
- [x] F1 threshold fitting is restricted to development validation data.
- [ ] Final metric implementation defines AUROC, AUPRC, F1, and macro aggregation precisely.
- [ ] Undefined/single-class per-label metric behavior is explicit and tested.
- [ ] F1 threshold search/tie-breaking behavior is explicit and tested.
- [ ] Held-out/test evaluation applies fixed validation-derived thresholds only.
- [ ] XGBoost uses train for fitting, val for tuning/threshold selection, and test only for final evaluation.

### Experiment configuration
- [x] Canonical 16 deep-training configurations are enumerated.
- [ ] Production hyperparameters frozen separately for ResidualCNN and WaveformTransformer.
- [ ] Structured lead-dropout probabilities frozen.
- [ ] Validation lead count / early-stopping monitor frozen.
- [ ] Batch size, learning rate, optimizer, weight decay, epochs/patience frozen.
- [ ] Pilot decisions documented without consulting held-out/test performance.
- [ ] Production training gate in scripts/train.py deliberately unlocked only after the above are complete.

### Provenance / outputs
- [x] Repository-root /data/ ignored by Git.
- [x] Checkpoint, prediction, metric, and figure output contracts documented.
- [ ] Production checkpoint metadata records run/config, architecture, strategy, held-out rotation, label/split provenance.
- [ ] Prediction artifacts preserve record identity and ordered label probabilities/masks.
- [ ] Metric artifacts preserve architecture/baseline, strategy, rotation, split, lead count, metric scope/name/value, and threshold provenance.
- [ ] Experiment outputs are generated locally and not committed except intentionally small report artifacts.

### Frozen scientific artifacts
- [x] Label-map v1 preserved.
- [x] Split manifests preserved.
- [x] Data/label/QA/split manifest subtrees protected from incidental integration edits.
- [ ] Final pre-experiment diff confirms no scientific artifact changed unintentionally.
- [ ] Any deliberate future artifact change requires explicit version bump/rebuild/re-audit.

### CI / integration
- [x] Current A/B/C/D/E and evaluation-contract CI passes.
- [ ] Final Person F integration CI passes on the exact head.
- [ ] Final STAG integration branch is 0 commits behind before merge.
- [ ] Final changed-file diff is recursively reviewed.
- [ ] Main remains untouched until the team explicitly decides STAG is release-ready.

## B. Deferred real-data / GPU gates

Do not perform these until all repository gates above that affect methodology or
execution have been frozen.

### Real-data engineering smoke
- [x] ResidualCNN standard/structured CPU engineering smoke passed during integration.
- [x] WaveformTransformer standard/structured CPU engineering smoke passed during integration.
- [ ] Final integrated F metric path consumes real validation predictions successfully.
- [ ] Real-data XGBoost smoke uses only saved train/val membership.
- [ ] No held-out/test rows are loaded during training, tuning, early stopping, or threshold fitting.
- [ ] Re-run CNN/Transformer real-data smoke **only if** final F integration or later shared-code changes touch trainer, prediction, masking, model, loader, or checkpoint execution paths.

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
- [ ] Pilot search budget is defined in advance.
- [ ] No held-out/test labels or metrics are inspected for model/hyperparameter decisions.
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
