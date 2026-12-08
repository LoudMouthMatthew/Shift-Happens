# Shifts Happen — V19 evidence audit, Stage 2

This is an incremental audit supplement to Stage 1, not the final manuscript. Stage 1 is included as its original ZIP. All six newly uploaded ZIPs and every targeted artifact were verified against the original pinned retrieval manifest.

## Reproduced

- 48 original neural models, 18 augmented directories, 20 XGBoost fits: 5,250 unique AUROC, AUPRC and F1 metric entries. XGBoost has a second independent sklearn-based check of its 300 entries; the two counts must not be added.
- All 1,400 saved validation threshold decisions maximize validation F1 (ties need not use identical numerical cutoffs).
- All 3,600 consolidated original metric entries agree with recomputation.
- 4,200 primary RQ3 stored-draw intervals; 6,000 secondary paired-effect intervals; 1,400 nominal 99% interaction sensitivity intervals.
- Configuration discrepancy resolved at the evaluation-metadata level: the later Ningbo Transformer configuration only adds runtime.n_test=33256. No checkpoint bytes independently rehashed in this pass.

## Limitations

No independent regeneration of all resampling draws, all unseen/corruption prediction-level metrics, probe refitting, or end-to-end training. The 2,800 additional primary RQ3 contrast intervals are not covered by the three-effect replicate arrays. The two ambiguous Chapman augmented identities remain excluded.

## Files

`official_prediction_audit.csv` contains all official test metric comparisons; `threshold_optimality_audit.csv` verifies validation objective optimality; `consolidated_point_audit.csv` cross-checks Stage 1 original metric rows. `rq3_*audit.csv` contain the interval reconstruction results. `stage2_summary.json` records coverage and limitations. The first broad sklearn neural audit timed out before exporting a complete table; the optimized `neural_audit.py` completed all 70 evaluation directories. `artifact_and_replicate_audit.py` contains the completed artifact, XGBoost and 95% interval verification logic. The 99% interval and config comparisons were performed separately using the recovered arrays and configurations. Inputs are the original research archives, six targeted ZIPs and collection index in /mnt/data.
