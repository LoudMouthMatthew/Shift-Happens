# Person B label/split decision process

This document fills the rationale/sign-off record referenced by `configs/labels.json`
and the repository README. It describes the current v1 artifacts; it does **not**
change or regenerate labels, manifests, or splits.

## 1. Proposal obligation

The submitted project proposal names the candidate labels as sinus rhythm/NSR,
sinus bradycardia (SB), sinus tachycardia (STach), and T-wave abnormality (TAb).
Before freezing them, the proposal says the team will:

1. check support across all four selected datasets; and
2. review the 2021 Challenge diagnosis-specific 12/6/4/3/2-lead results to ensure
   the labels are sufficiently represented and suitable for diagnosis-specific
   reduced-lead analysis.

The proposal does **not** define a numeric reduced-lead degradation threshold for
label inclusion. Reduced-lead sensitivity is an outcome to measure, not a
selection criterion that must be large.

## 2. Cross-dataset support

The current B audit applies a minimum of 100 included positives per dataset. All
four candidate targets clear that rule by a wide margin. The exact frozen counts
are in `manifests/labels/label_map.json` and
`manifests/labels/label_audit.json`.

The support rule is a project choice used to avoid extremely sparse targets. It
must not be presented as a rule from the PhysioNet Challenge.

## 3. 2021 reduced-lead evidence review

Primary sources reviewed:

- PhysioNet/CinC Challenge 2021 results:
  https://moody-challenge.physionet.org/2021/results/
- Reyna et al., *Will Two Do? Varying Dimensions in Electrocardiography:
  The PhysioNet/Computing in Cardiology Challenge 2021*.
- Natarajan et al., *Convolution-Free Waveform Transformers for Multi-Lead ECG
  Classification*, CinC 2021.

All four candidate SNOMED diagnoses are scored Challenge diagnoses and the
official results provide per-class AUROC/AUPRC/F-measure tables for the 12-, 6-,
4-, 3-, and 2-lead hidden test sets. This makes them directly analyzable under
the lead conditions used by this project.

Natarajan et al. provide an architecture-specific diagnosis-level sanity check:
their waveform Transformer reports similar AUROC trends across lead subsets,
approximately 0.97 for Challenge NSR across subsets, roughly 0.98--0.99 for
tachycardia/bradycardia, and lower but still high T-wave-abnormality AUROC
(about 0.88--0.90). These numbers are **not** used as expected project scores or
as a selection threshold; they only support that the candidate diagnoses have
meaningful per-class reduced-lead behavior to analyze.

## 4. Important NSR semantic caveat -- project decision recorded

The Challenge mapping names SNOMED 426783006 "Sinus rhythm" with abbreviation
`NSR`. The current project v1 target is more restrictive: it treats that code
as positive only when SB, STach, AF, and AFL codes are absent.

That harmonization changes some records, especially in PTB-XL, and is a project
semantic decision rather than an official Challenge equivalence. Audit-round-2
quantified the difference against the direct Challenge-code interpretation:
655 included records differ (631 PTB-XL and 24 Ningbo; Georgia and
Chapman-Shaoxing are unchanged).

On 2026-11-10, after reviewing this evidence, the project owner chose the
conservative no-regeneration path: **preserve the frozen v1 harmonized values**
and describe them explicitly as a project-specific harmonized NSR / sinus-rhythm
target. The project must not claim that this extra exclusion rule is the official
PhysioNet/CinC Challenge definition of SNOMED 426783006.

This decision does not change any label values, manifests, or split membership.
If the team later changes the rule, the label-map version must be bumped and all
dependent label/split artifacts must be deliberately rebuilt and re-audited.

## 5. Splitting decisions

The current saved rotations use:

- four leave-one-dataset-out outer test rotations;
- one deterministic train/validation assignment per source dataset, reused across
  every rotation in which that dataset belongs to the development pool;
- connected groups over reliable non-empty patient IDs and exact waveform hashes;
- `StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)`, with fold 0
  used as the canonical validation fold.

The held-out dataset is never used for split selection, early stopping, threshold
selection, or hyperparameter tuning.

Fold 0 is a project choice, not an empirically optimized fold. Audit-round-2 adds
a stability check over all seven possible validation folds; those alternative
folds are diagnostic only and do not replace the committed split manifests.

## 6. Duplicate semantics

Exact Chapman-Shaoxing/Ningbo copies are de-duplicated by excluding the Ningbo
copy. Two different questions must remain separate:

- do the two copies have different raw diagnosis-code sets?
- do they produce different values for the current K target labels?

Audit-round-2 independently recomputes both. For the current committed table,
71 Ningbo copies are excluded; 42 pairs differ in raw diagnosis codes, while
0 pairs differ in the four current target labels.

## 7. Sign-off state

Engineering status:
- cross-dataset support audit: complete;
- held-out/split leakage QA: complete;
- reduced-lead evidence review: documented;
- duplicate-conflict semantics: corrected in audit-round-2 code.

Scientific decision recorded on 2026-11-10:
- preserve the frozen v1 harmonized NSR target values;
- describe the target explicitly as project-specific harmonization;
- do not present the SB/STach/AF/AFL exclusion as an official Challenge rule.

No scientific artifact was regenerated or replaced for this sign-off.
