# Shifts Happen — V19 evidence consolidation (audit stage 1)

This package is an evidence checkpoint, not the final manuscript. No original evidence is changed.

## Verified
- Eight ZIP archives opened and CRC-checked; 23,453 checksum-manifest entries recomputed (overlapping artifacts counted by archive). One older export had no SHA manifest.
- 715 successful CPU task-result hashes and 16,410 point contrast algebra rows checked.
- All 1,460 V17 RQ1 CIs and standard errors independently reconstructed from 68 saved 2,000-by-10 score arrays; matched to task rows and exports. This is **not** full resampling from probabilities.
- All 60 source probe conditions (240 balanced-accuracy estimates), 3,248 corrected descriptive conditional rows, and 148 exclusions independently verified from saved fitted predictions and frozen manifests. Pair point differences checked for all 348 RQ2 interval rows; full RQ2 interval resampling remains outstanding.
- Four frozen rotation hashes and within-rotation group, known patient-ID and physical hash split isolation verified.
- Historical V18 table bytes agree across the two manuscript packages. Later GitHub-upload V18 used as reference. RQ3 historical tables retained (not independently regenerated in this pass). V16 reused unseen CSV lacked dataset, architecture, seed and lead fields for 280 rows; restored them from hash-verified GPU task references. One changed historical config object (Ningbo standard augmented Transformer) identified in archive_version_differences.json; preserve both source archives, do not silently treat them as identical. The run/evaluation/config provenance requires a separate check before making final claims.
- Core F1 point estimates included; no F1 confidence intervals fabricated. All core AUROC and AUPRC paired intervals retained.

## Outputs
- tables/core_matched.csv: 1,800 rows, all 24 matched original model pairs, five masks, five diagnosis scopes and three metrics; CIs for rank metrics only.
- tables/unseen_contrasts.csv: 8,680 rows; 124 comparison groups x seven contrasts x ten scopes.
- tables/rq2_probes.csv: 420 rows (60 x 7); tables/rq2_pairs.csv: 348 rows (116 x 3).
- tables/rq3.csv and rq3_secondary.csv: preserved V18 7,000 and 6,000 rows.
- tables/dataset_prevalence.csv and split_audit.csv: recalculated from frozen manifests.
- audit_summary.json, archive_audit.json, task_counts.json, archive_version_differences.json: audit records.
- targeted_missing_artifacts.json: exact name/generation list for primary reproduction, optional historical score caches, optional representation refit. All listed reference resolutions were resolved in available inventories, not queried against live GCS.
- primary_retrieval_manifest.json: 8,162 objects (459.92 MiB), all with declared SHA-256; only this subset is embedded in the separate two-cell retrieval notebook. Includes 400 historical original predictions, 180 augmented predictions (including ambiguous aliases for sensitivity), 40 XGBoost predictions, historical referenced inference chunks, and 140 RQ3 replicate arrays. Excludes raw waveforms, checkpoints, 6,224 optional historical score caches, and 3,578 optional embedding/engineered representation dependencies. The latter are not necessary for recalculating fixed-probe metrics from stored fitted labels.

## Next steps
Run the targeted collector on a standard CPU runtime and supply all parts. It does not write to GCS or require GitHub. It is syntax-checked, not tested against live authenticated GCS. An unavailable pinned generation is recorded as a failure; no silent substitution of a newer generation. Then independently reproduce historical classification metrics and statistical intervals from underlying saved predictions; reconcile RQ3 and update claim mapping before final manuscript. Do not present this package as completed end-to-end replication. The existing Colab archives remain the source evidence; do not delete them.

## Reproduction
consolidate.py reads the named original archives and supplied worker source from /mnt/data. It recreates the tables and audits. Requires NumPy, pandas and scikit-learn. No raw waveform or checkpoint operations. The script is tied to the archived file names/layout.
