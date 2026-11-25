# Poster handoff V18 — claim and evidence audit

**Cutoff:** 2026-11-25 13:51:46 UTC. **Scope:** scientific handoff for the poster, not the subsequent final course report. V17 was 48 pages; V18 is a seven-page rewrite (including references) using the original ICML style, title and author order. No further experiments or repository changes were performed.

## What was actually checked

- All 48 pages of V17 were visually surveyed and extracted as numbered text; the earlier 24-category issue register is included as `V17_Preliminary_Audit.md`. The old report is preserved. This was a targeted page-by-page audit, not an independent factual certification of every one of its discarded sentences. The rewrite does not carry forward unchecked historical claims simply to preserve coverage.
- Three evidence archives passed ZIP integrity and 17,885 listed SHA-256 checks (13,675 historical, 4,185 V15, 25 recovery). Five handoffs matched their pinned digests. All 451 task result hashes matched. All four A failed identities and the B failed condition and four missing pairs were reconciled to their recoveries.
- Recomputed 1,000 original/replication official strategy point contrasts and 800 four-way interactions from saved evaluation metrics. Checked 14,330 V15 primary contrast rows and 6,000 secondary corruption point contrasts against saved components; checked 392 RQ2 probe points from confusion matrices and 306 paired differences. Intervals were read from verified worker output, not independently regenerated from binary draws. The historical XGBoost archive is separately pinned; four saved rotation tables were used.
- The frozen repository code, methodology, labels and model definitions at 73a98b5 and extension code at 4d64b1c were inspected. Source code is not proof that all training ran exactly as intended; archived configurations and evaluation identities provide additional provenance. No waveform-level recomputation, fresh model inference or independently re-run bootstrap draws were performed in this audit.

## V17 issue dispositions

| ID | V18 disposition |
|---|---|
| A01 | Corrected: reject unexpected rate and excessive length; no resampling or truncation. |
| A02 | Corrected: known patient identifiers and exact duplicate groups only; unknown links remain possible. |
| A03 | Corrected: separate sigmoid label scores; no statistical independence claim. |
| A04 | Corrected: pooled feature interface attributed to extension implementation. |
| A05 | Corrected: held-out rotation heterogeneity is not an identified causal domain-shift penalty. |
| A06 | Corrected: core I/II is distinct from unseen I/V2 and II/V2. |
| A07 | Replaced obsolete augmentation progress with cutoff results. |
| A08 | Corrected: exclude ambiguous Chapman CNN identities, and enumerate all four alias choices as sensitivity. |
| A09 | Corrected: distinguish physical checkpoints, logical identities, unambiguous pairs and actual CI denominators. |
| A10 | Qualified: augmentation-associated differences, not an isolated treatment effect; same-GPU clean comparisons for corruption. |
| A11 | Replaced outstanding statuses with verified completed V15 queue and disclosed experimental gaps. |
| A12 | Scoped evidence verification precisely; no assertion of fresh independent inference or bootstrap reruns. |
| A13 | Removed exploratory p-value counts. Retained nominal intervals and explicitly local five-perturbation sensitivity. |
| A14 | Preserved verified 20-pair core result. |
| A15 | Preserved frozen cohort, design, model, mask and optimizer facts. |
| A16 | Preserved fixed XGBoost recipe and scores recalculated from archived evaluation tables; omitted unsupported feature-importance interpretation. |
| A17 | **Preliminary audit correction:** the published Nejedly conference PDF lists Nejedly, Ivora, Smisek, Viscor, Koscova, Jurak, Plesinger, matching V17. The differing program/index order was not evidence that V17 was wrong. V18 preserves published order. |
| A18 | Reduced literature claims to specific prior methods; removed broad cross-database-vs-lead ranking claim rather than transfer Challenge conclusions to our metric. |
| A19 | Removed GPU availability speculation and Huang Affair. |
| A20 | Removed scripted Q&A and rhetorical filler. |
| A21 | Removed course-theory and presentation-script digressions. |
| A22 | Replaced repeated manuscript/appendix with a single paper. |
| A23 | Rebuilt complete editable LaTeX, regenerated figures and visually inspected rendered pages; no unresolved cross-references or overfull boxes in final compile. |
| A24 | Included complete source, scripts, aggregate tables, verification record and source archive hashes. No claim that missing original main-manuscript LaTeX was recovered. |

## Retained V18 claim register

The following source line ranges refer to the included `main.tex` (paragraphs may occupy one long source line). They cover substantive retained text, tables, figures and equations. Numeric tables are backed by the listed generated CSVs. Interpretation paragraphs were reviewed against the design limitations rather than treated as separately measured results.

| TeX lines | Claim or object | Evidence / check |
|---|---|---|
| 12–22 | Title/authors | Original V17 title and author order; unchanged ICML template. |
| 26 | Abstract | Cohort map; core_macro.csv, unseen_overall.csv, source_probes.csv, corruption_overall.csv, verification.json; same scope as body. |
| 30–32 | Motivation and prior work | Challenge primary paper; Nejedly, Natarajan, Han and Oh cited publications; no new architecture claim; RQs preserved. |
| 36–49 | Cohort and label counts | Frozen manifests/labels/label_map.json; 77,333−1,609−71=75,653; positive counts and NSR exclusion rule; four nonexclusive labels. |
| 51–61 | Preprocessing and rotations | src/data/preprocessing.py, loader.py, frozen split manifest and methodology; patient caveat. |
| 64 | Model structures | src/models/residual_cnn.py, waveform_transformer.py; masked pooling and padding caveat; output logits and sigmoid. |
| 66–77 | Named masks and training distribution | src/masking/lead_masks.py; frozen methodology; unseen worker task identities. |
| 80 | Training and replication | doc/final_methodology.md; configs/production_hparams.json; saved evaluation and configuration identities; 16+16+8=40. |
| 82 | XGBoost | src/baselines/features.py and xgboost_baseline.py; four rotations × five lead-specific bundles. |
| 84–89 | Metrics, contrasts and uncertainty | src/evaluation/metrics.py, bootstrap.py; V15 method records; algebra for R_L; explicit fixed-model and multiplicity limits. |
| 93–97 | Absolute core scores, figure 1 | core_seed42.csv, xgboost_means.csv; make_figures.py, discrete named-mask caveat. |
| 98–110 | Strategy effects/table 4 | core_macro.csv and core_robustness_interactions.csv; 20 per metric/lead; 160 macro interaction rows, 158 positive CIs. |
| 112 | Diagnosis-specific gains | core_two_diagnosis.csv; no uniform individual benefit claim. |
| 115–126 | Unseen robustness/table 5 | unseen_overall.csv and unseen_arch.csv; 104 groups, 96 positive AUROC intervals, 97 positive points; full-lead loss contrast. |
| 127 | Same-count mask interactions and coverage | unseen_overall.csv, rq1.csv and worker coverage; lead identities matter; no arbitrary-device claim. |
| 131–142 | Dataset performance/table 6 | core_seed42_rotation.csv; corrected direct extraction of eight two-lead score pairs; not a causal transfer penalty. |
| 144–146 | Source probes and solver recovery | src/analysis/source_probe.py, V15 B probe task inputs and recovery handoff; development train-to-val only; actual iterations 1006/1061/927. |
| 148–152 | Probe scores/figure 2 | source_probes.csv, rq2_probes.csv; balanced accuracy independently computed from confusion matrices. |
| 154–165 | Matched source probe comparisons | source_pairs.csv and rq2_pairs.csv; point differences and matching backends; 56 conditions, 102 pairs. |
| 169–180 | Augmentation parameters and lineage | configs/augmentation_mild.yaml, src/augmentation/perturbations.py; saved_metrics.csv, clean_augmentation.csv; 18 directories, 16 identities, 14 unambiguous. |
| 181–192 | Clean augmentation/table 9 | clean_augmentation.csv, augmentation_alias_sensitivity.csv, rq1.csv five Ningbo recovery-ready groups; all shown intervals from task records. |
| 195–200 | Matched corruption and interaction | rq3.csv; GPU V8 task specifications and protocol; four-way algebra; 140 comparisons. |
| 201–216 | Corruption by type/table 10/figure 3 | corruption.csv, corruption_overall.csv, rq3.csv; nominal local 99% interval sensitivity, not study-wide adjustment. |
| 219–223 | Discussion | Limits on claims justified by prior verified contrasts and design; no clinical deployment or causal mechanism claim. |
| 226–228 | Cutoff and reproducibility | verification.json, task_inventory.csv; no post-cutoff results. |
| 231 | Conclusion | Synthesis of the audited RQ1–RQ3 findings; no new numerical or causal claim. |
| 233–234 | References | references.bib; restricted to cited publications; publisher/official records checked for titles and author ordering, DOI/URL retained. |

## Reference traceability

- Challenge: https://doi.org/10.23919/CinC53138.2021.9662687 ; official dataset resource https://physionet.org/content/challenge-2021/1.0.3/ .
- Nejedly et al.: https://doi.org/10.22489/CinC.2021.014 (published paper author order takes precedence over program metadata).
- Natarajan et al.: https://doi.org/10.22489/CinC.2021.026 .
- Han et al.: https://doi.org/10.22489/CinC.2021.080 .
- Oh et al.: https://proceedings.mlr.press/v174/oh22a.html .
- Chen and Guestrin: https://doi.org/10.1145/2939672.2939785 .

## Remaining limitations

V17's discarded 5,047 extracted lines were not individually certified against every possible source; the preliminary register is not a proof that there are no other errors in the obsolete document. This package instead checks the retained V18 claims and does not reuse the obsolete prose or its figures. Per-record predictions and bootstrap binaries are not included. Point-contrast and checksum validation cannot guarantee the correctness of every underlying inference or sampling computation. The Chapman checkpoint ambiguity, missing alternate-mask and 12-lead embedding conditions, partial seed replication, unknown patient links and fixed-perturbation scope remain open limitations. No claim of exhaustive coverage or clinical validation is made. Template emits its existing footskip warning; the rendered pages are legible and the style file was not changed.
