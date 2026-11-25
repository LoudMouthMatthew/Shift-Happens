# Research results

Curated scientific evidence for the Shift Happens CSCI 566 project. The frozen training code, split manifests and runtime outputs are unchanged.

The aggregate summaries here reflect the V15 export collected on November 25, 2026: 442/451 committed successful analyses (RQ1 105/109, RQ2 157/162, RQ3 180/180). Four RQ1 and five RQ2 recovery tasks were outstanding at the export cutoff. The corrected 48-page V17 report predates those statistical results.

The full evidence import will place production, replication and augmentation evaluation records and RQ1–RQ3 aggregate analyses in this directory; the report and available LaTeX will go in doc/report/, and execution notebooks in scripts/orchestration/analysis/. The present commit contains the two aggregate summary CSVs and this index only. It is not the complete artifact import.

Frozen experiment commit: 73a98b52d4013ce0c06640b3518286d003236348
Extension implementation commit: 4d64b1cdd2910f1da7f99a583e31c8d15929b2ac

Raw ECG data, checkpoints, individual predictions, embeddings and bootstrap binaries remain outside Git. Source identifiability is not proof of memorization. Confidence intervals describe fixed-model sampling uncertainty; repeated comparisons are not independent experiments.

## Poster handoff and orchestration paths

The V18 poster cutoff completed all 451 scheduled analyses. See `doc/report/v18/` for the reconciled report and final tables; the original V15 snapshot above is historical. Archived Colab worker cells and notebooks have moved to `scripts/orchestration/analysis/` without content changes, consistent with the existing core portability guardrail. The artifact checksum manifest uses the new paths.
