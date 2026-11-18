# Person F: XGBoost resume contract

Status: Steps 4 through 6 incremental extraction, extraction resume and
restart-safe baseline execution are implemented. Operator real-data verification
and PR handoff remain outstanding.
See `doc/person_f_baseline.md`.
Base: `465d3e1cfac9be4cb85a23f309d8f2abb883e871` on
`feature/xgboost-resume`. Final PR targets `STAG`.

## Purpose and preserved behavior

The study compares reduced-lead robustness under held-out-dataset shift.
Restart safety lets the operator finish the fixed classical reference without
changing the experiment or restarting all completed extraction/fitting work.

Preserve these contracts:

- B's committed rotations, stable record identities, label order and masks.
- A's calibration, canonical lead order, 500 Hz / 10-second input, valid-time
  masking, padding and raw waveform hash checks for newly loaded records.
- `waveform-summary-v1.1`: the same 120 float32 features, including zero feature
  blocks for masked leads and exclusion of padded samples.
- The shared 12/6/4/3/2 masks; separate matching-lead models for every rotation.
- Fixed XGBoost parameters, supplied seed, training-only fitting, single-class
  fallback and existing save/reload prediction tolerance.
- Explicit threshold policy; primary reporting uses per-lead development-only
  thresholds. `shared-12` remains an explicit sensitivity analysis.
- Existing prediction/result schemas, metric conventions and held-out boundaries.

The proposal planned this reference; the midterm describes its implementation
and incomplete full baseline results. The later task packet updates core deep
production from the historical 9/16 to 16/16. Older evaluation prose describing
threshold policy as undecided does not override the current frozen methodology.

## Public behavior

Opt-in `extract --resume`, `run --resume`, and corresponding Python keyword
arguments defaulting to false are implemented.

- Without resume: retain refusal to overwrite an existing output directory.
- With resume: require a recognized, versioned state belonging to this workflow;
  a missing, unknown or malformed state is an error, not an inferred fresh run.
- An already-complete compatible run is validated and returned without loading
  raw waveforms, refitting models or rewriting completed artifacts.
- Never infer completion from directory/file existence or a row counter alone.
- Never auto-upgrade a legacy output directory into resumable state. Existing
  legacy complete feature caches retain their current fresh-baseline read path;
  they cannot claim the new durable-state guarantees.

## Durable state and provenance

Use a versioned `progress.json` in each output root and retain `INCOMPLETE` until
verified finalization. The state contains workflow kind, immutable provenance,
planned work units, committed artifact relative paths/hashes and completion state.
Store no credentials, absolute source paths or machine-specific usernames.

Extraction provenance includes existing `cache_metadata`, ordered record and
split membership, label/mask identity, physical waveform hashes from the frozen
rotation, lead definitions, chunk size, resume schema/implementation fingerprint,
and relevant numerical/loader dependency versions. Pin effective configuration
and label order as well as file hashes; do not depend on incidental dataframe
indices. A changed data-root location alone does not invalidate portable state.

Baseline provenance additionally includes all 15 input-cache hashes, seed,
fixed parameters, threshold policy, baseline/evaluation implementation hashes,
and relevant XGBoost/numerical/evaluation dependency versions. Validate inputs
before accepting saved model or prediction stages.

Provenance mismatch fails with a useful reason and leaves existing artifacts
unchanged. Do not offer a force-reuse flag that bypasses verification. Git HEAD
is informative, not the sole compatibility test: unrelated documentation commits
must not invalidate numerical work.

## Extraction units

Use fixed chunks of 256 records per split, with a smaller final chunk. A committed
chunk contains all five lead-condition feature arrays plus ordered record keys,
record IDs, datasets, labels, label masks and chunk provenance. Load each new
record once for all five conditions. Never carry a chunk across split boundaries.

Before reusing a chunk, verify its SHA256, schema, finite `[N,120]` arrays for each
lead count, exact expected identity sequence, labels/masks and provenance. Check
unique identities and complete, nonoverlapping coverage across chunks. Do not
accept a prefix merely because its record count matches.

After extraction, assemble the existing 15 `train/val/test_{lead}.npz` archives
in authoritative manifest order, preserving their public fields and metadata.
Verify them with the current cache reader and record their hashes in the new
state. Publish existing `cache.json` and completion only after all 15 pass.
Resume validation also checks these hashes before reuse; new-state consumers
must not silently fall back to legacy validation when the new state is invalid.

Committed chunks can be reused without rereading their raw waveforms: they pin
the audited physical hashes and have their own content hashes. This assumes
the frozen audited source collection remains immutable; it does not prove that
unused raw files on disk have not subsequently changed. Newly processed records
still undergo A's waveform verification. Production source-integrity auditing
remains an operator responsibility.

## Baseline units

Commit each lead-specific model bundle only after fit, native JSON save, hash
verification, reload and the existing training-prediction equivalence check.
Keep support counts and measured reload error. An interrupted fit restarts that
lead model from scratch; this task does not resume inside boosting iterations.
Previously committed compatible lead bundles are loaded rather than refitted.

Once all five bundles are committed, publish the same aggregate model index and
resolved config used for experiment identity. Commit each of the ten validation/
test prediction files only after existing schema, identity, labels/masks and
experiment checks. Predictions must reference the final model/config hashes.

Treat evaluation plus figure generation as one recoverable final stage. Build
it in staging, validate outputs, and publish only when the stage succeeds. A
failure here must not refit models or regenerate already committed predictions.
Preserve the current baseline return value on fresh and already-complete calls.

Baseline state commits an exact ordered prefix of 17 units: five model bundles,
one index/config identity, ten predictions and one evaluation directory. Each
unit has a file-hash manifest; model units also preserve support/reload metadata.
Fresh and resumed calls return the same result-row list interface. See the
baseline guide for commands, state compatibility rules and recovery behavior.

## Writes, interruptions and recovery

Allow only one writer per output root; a second writer fails before mutation.
Use a process-lifetime lock that is released on process death; the mere existence
of an old lock file must not require unsafe automatic lock stealing.

For each unit: write into a private staging location on the same filesystem,
flush/sync files, validate, publish with atomic rename, then atomically replace
and sync the progress state. Sync parent directories where supported. Document
local-filesystem support limits; no claim of GCS/object-store transaction safety.

The state is the commit record. If a crash occurs after publication but before
the state update, that output is uncommitted and cannot be reused. Report and
quarantine only recognized workflow-owned uncommitted artifacts before retrying
the affected unit. Never delete or overwrite unknown files. Unknown layouts
fail with a diagnostic. Partial bytes never enter a completed work unit.

Missing or hash-invalid artifacts referenced as committed are corruption:
fail loudly rather than silently recomputing them or downgrading completion.
Uncommitted partial staging work is recoverable, but is never treated as valid
cached progress. Initialization interrupted before a valid state exists fails
safely and requires a fresh output directory.

Finalization order: validate all committed required artifacts, atomically mark
state complete, then remove and sync `INCOMPLETE`. A crash between these last
steps leaves the consumer blocked; resume verifies completion and removes the
marker. Complete state with failed verification is an error. Incomplete state
without its marker is also blocked from consumption and is repaired only by
explicit resume after validating state. Removing a marker cannot certify success.

## Acceptance evidence and minimal change scope

Expected changes: `scripts/run_xgboost.py`, orchestration in
`src/baselines/xgboost_baseline.py`, a small baseline-owned persistence helper if
needed, focused resume tests, and baseline usage documentation. Keep feature
math, shared data/masks, evaluation science, models and training code unchanged.

Extend existing tests with small local fixtures:

1. Fresh extraction/run preserves current archives and result interfaces.
2. Interrupt extraction mid-chunk, after publication and before state commit,
   and during finalization; resume has exact identity coverage and identical
   feature arrays/labels/masks to an uninterrupted run.
3. Interrupt model fit, bundle publication, prediction writing and evaluation;
   verify committed units are reused and incomplete units are retried.
4. Reject changed split, labels, feature/config/code provenance, seed, threshold
   policy, dependencies and input hashes, with no writes on mismatch.
5. Reject corrupted/missing committed files, duplicate/wrong IDs and malformed
   state; test recognized orphan recovery and rejection of unknown files.
6. Validate complete-state no-op, both completion/marker crash windows and
   single-writer exclusion/release after termination.
7. Preserve leakage tests proving only matching-lead train rows reach fitting
   and only development validation supplies threshold selection.

Compare arrays, prediction values within the existing supported numerical
contract, identities, thresholds and result semantics. Do not require identical
compressed archive bytes or timestamps across independent runs. Use controlled
fixtures for exact interruption equivalence, and real XGBoost fit/reload where
available. Run focused tests followed by the complete offline suite.

Pre-change targeted baseline: 80 passed plus 33 subtests, zero skips, covering
`test_xgboost_baseline.py`, `test_metrics.py`, `test_evaluation.py`,
`test_evaluation_contracts.py`, and `test_results_schema_contract.py`.
This is synthetic engineering evidence, not production ECG validation.

The packet's companion starter prompt is absent locally; this plan uses the
task packet and verified code/tests. Local `main.pdf` and
`Shifts Happen Midterm Report.pdf` have been confirmed as the required versions.
Operator handoff must include recovery commands, filesystem assumptions, exact
test results and remaining real-data verification steps.
