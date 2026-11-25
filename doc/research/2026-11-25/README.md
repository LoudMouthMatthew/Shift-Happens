# Research snapshot — November 25, 2026

This branch is a reviewable archive of the research handoff and aggregate analysis results. It does not change the frozen experiment implementation, splits or model configurations.

## Snapshot status

| Worker | Scheduled | Committed PASS | Outstanding |
| --- | ---: | ---: | ---: |
| CPU A V15 | 109 | 105 | 4 |
| CPU B V15 | 162 | 157 | 5 |
| CPU C V15 | 180 | 180 | 0 |
| Total | 451 | 442 | 9 |

Source: `Shift_Happens_V15_Consolidated_20261125T124632343212Z_9da37aa9.zip`, export completed 2026-11-25 12:48:38 UTC. The exported collection contains 4,159 downloaded files, zero download failures and zero parsing issues. All 4,185 manifest checksums were verified independently.

CPU A recovery was launched after this snapshot and is not included here. CPU B has one failed source probe and four dependent comparisons still outstanding. Do not present the scheduled count as a completed count.

## Provenance

- Frozen experiment commit: `73a98b52d4013ce0c06640b3518286d003236348`
- Extension implementation commit: `4d64b1cdd2910f1da7f99a583e31c8d15929b2ac`
- Corrected V17 report (48 pages) SHA-256: `f47ff420898cc0d2e41b125cdb171e042250cc34dd30e318634127b90505edc9`
- Corrected V17 source bundle SHA-256: `32068031441e57297c620b798dff3e637b42d63853183e61b96bfdc2d216da29`
- V15 consolidated export SHA-256: `9da8bd77f2cf62b3e9e8d439e8003c40ea00149371a672c323cd187cbd4ae29f`

The V17 report predates the latest V15 statistical analyses. Those results are a separately versioned evidence snapshot, not a revision of the report. The exact later manuscript LaTeX is unavailable; the corrected core is preserved as PDF, and the appendix source is editable.

This initial index is committed ahead of the bulk artifact import. Raw ECG records, per-record predictions, neural embeddings, model checkpoints and bootstrap binaries remain outside Git. Aggregate report tables and figures belong in this curated documentation snapshot, not in the ignored runtime outputs directories.
