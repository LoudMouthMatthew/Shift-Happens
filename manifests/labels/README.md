# Label manifests (Person B)

Frozen label map **v1** (2026-11-07, K = 4). Built by `python -m scripts.build_labels` from
A's `manifests/data/dataset_manifest.csv.gz`. Do not edit by hand.

| File | Content |
|---|---|
| `label_map.json` | Frozen labels: `index` order = column order of every `[K]` label tensor (`y_NSR`, `y_SB`, `y_STach`, `y_TAb`), SNOMED rules, equivalences, support counts, upstream/reference hashes. `mask_columns` is empty in v1. |
| `record_labels.csv.gz` | One row per A manifest row (77,333): A's keys, `training_eligible`, `exclusion_reasons` (A's then B's), `y_*`. 75,653 rows have `training_eligible = 1`. |
| `label_support_raw.csv` | Positives/prevalence per (equivalence-merged) SNOMED code × dataset, over all indexed and over included records. |
| `rhythm_cooccurrence.csv` | Included set: per dataset, pairwise counts for NSR, SB, STach, AF, AFL, sinus arrhythmia (SA). |
| `label_audit.json` | Sanitization log: exclusions by reason, duplicate copies, unmapped codes, NSR raw vs harmonized counts. |
| `reference/` | Official Challenge 2021 `dx_mapping_scored.csv` / `dx_mapping_unscored.csv` (evaluation-2021 `e2a75fc`), hashes pinned in `configs/labels.json`. |

Read through `src/data/splits.py`: `load_label_map()`, `label_columns()`, `mask_columns()`.
