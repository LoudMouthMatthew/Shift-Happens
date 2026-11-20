# Person F handoff: resumable XGBoost workflow

Reviewed: 2026-11-17. Branch: `feature/xgboost-resume`.
Base: `465d3e1cfac9be4cb85a23f309d8f2abb883e871`.
PR target: `STAG`. Implementation and synthetic verification are complete;
operator real-data acceptance remains outstanding.

## Change summary / proposed PR description

Interrupted feature extraction and baseline execution previously required new
output directories. This change adds explicit `extract --resume` and
`run --resume`, with versioned progress, provenance and artifact hashes. Verified
completed work is reused; recognized uncommitted work is preserved in quarantine
and retried. Incompatible, missing or corrupted committed state fails before
recovery changes. Fully completed compatible runs validate and return without
refitting, repredicting or rewriting completed artifacts.

Extraction commits 256-record chunks by default and assembles the same 15 final
feature archives. Baseline execution commits 17 ordered units: five lead-specific
model bundles, one index/config identity, ten predictions and one evaluation/plot
directory. An interrupted fit restarts its entire unfinished lead bundle; this
does not checkpoint individual boosting iterations.

Suggested PR title: **Make XGBoost extraction and baseline execution resumable**.

## Files to include

| Files | Purpose |
|---|---|
| `scripts/run_xgboost.py` | Opt-in resume flags and extraction chunk size. |
| `src/baselines/xgboost_baseline.py` | Incremental extraction, provenance, stage validation and recovery orchestration. |
| `src/baselines/extraction_progress.py` | Synced staged writes, atomic JSON commits, process-lifetime locks and quarantine. |
| `src/baselines/baseline_progress.py` | Baseline state/layout validation, directory publication, hashing and saved result loading. |
| `tests/test_xgboost_extraction_progress.py` | Incremental extraction and partial-write checks. |
| `tests/test_xgboost_extraction_resume.py` | Resume equivalence, stale/corrupt state, recovery and writer/process checks. |
| `tests/test_xgboost_baseline_resume.py` | Model/prediction/evaluation recovery, metadata checks and native XGBoost resume. |
| `tests/test_xgboost_workflow_integration.py` | Combined synthetic extraction-to-baseline interruption/resume check. |
| `doc/person_f_baseline.md` | Usage, recovery behavior, compatibility and test history. |
| `doc/xgboost_resume_contract.md` | Durable-state contract and preserved scientific boundaries. |
| `doc/person_f_resume_handoff.md` | This review and PR/operator handoff. |

## Final review findings

No blocking implementation issue was found in the combined review.

- AST comparison against the base confirms that `XGBoostBaseline` (including
  fit/save/load), `PARAMETERS`, `RELOAD_ATOL`, reload comparison, `cache_metadata`,
  `_save_features` and `read_features` are unchanged.
- The 120-feature recipe, preprocessing, lead masks, labels/splits, metric code,
  threshold policies and deep-model/trainer code are unchanged. No frozen config
  or manifest changes are included; B's manifest pin does not require an update.
- New index/config JSON uses stable key ordering. Existing JSON fields, NPZ
  fields and result schemas are preserved. All new state paths are relative.
- Candidate files contain code/documentation/tests only: no raw ECGs, generated
  feature caches, weights, predictions or clinical performance results.
- Changed/new files passed checks for machine-specific paths, credential-like
  material, unexpected file types and oversized artifacts. `git diff --check`
  passed. Generated checkpoint/cache paths remain ignored by Git.

## Validation evidence

Final complete offline regression: **425 passed, 33 subtests passed, zero failures
or skips** in 92.99 seconds. The 66 warnings are from existing WFDB/pandas
deprecations and a training-test tensor conversion; none failed the test gate.
The newly added combined workflow test also passed separately before the full run.

Command from the repository root using the project Python environment:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m pytest -q -p no:cacheprovider --disable-socket tests
```

Evidence includes fresh and interrupted/resumed equivalence, exact record and
label coverage, unchanged committed files, malformed/stale/missing/corrupt state,
unknown-file preservation, no-op completion, completion-marker crash windows,
writer exclusion, process-exit lock release, valid evaluation artifacts and CLI
forwarding. The combined integration check confirms that new-style extraction
caches feed baseline execution directly and remain unchanged during fitting.

Native XGBoost is exercised on synthetic features for fit/save/load and resumed
versus fresh probability comparison. Most fault injection uses an explicit stub
classifier so orchestration can be isolated. These checks are engineering
evidence and do not establish real ECG performance or production readiness on GCS.

Verification environment: Python 3.12.13; NumPy 2.5.4; SciPy 1.18.1; pandas 3.1.1;
scikit-learn 1.9.1; PyTorch 2.15.0; WFDB 4.3.1; XGBoost 3.4.1;
matplotlib 3.11.2; Pillow 13.0.0; pytest 9.2.0; pytest-socket 0.8.1.
macOS native XGBoost used the installed OpenMP runtime. These are verification
versions, not a new requirements file; a run pins its own environment for resume.

## Commands and recovery

Full usage: [baseline guide](person_f_baseline.md).
State rules: [resume contract](xgboost_resume_contract.md).

For a fresh operator smoke run, set `ECG_DATA_ROOT` to the directory containing
the committed rows' `relative_header` paths, then run:

```bash
python -m scripts.run_xgboost extract \
  --holdout Ningbo --smoke --data-root "$ECG_DATA_ROOT" \
  --output-dir outputs/checkpoints/xgb_features_Ningbo_smoke \
  --chunk-size 256

python -m scripts.run_xgboost run \
  --holdout Ningbo --smoke --seed 42 \
  --feature-dir outputs/checkpoints/xgb_features_Ningbo_smoke \
  --output-dir outputs/checkpoints/xgb_Ningbo_smoke \
  --threshold-policy per-lead
```

After interruption, repeat the relevant command with `--resume` appended and
identical settings. Keep the thread limits shown in the test command. Without
`--resume`, existing output directories still fail rather than being overwritten.

- `progress.json` is the commit record; `INCOMPLETE` blocks unfinished output.
- `.extraction.lock` / `.baseline.lock` are OS-managed locks. Process exit
  releases them; do not delete a lock file to take over a live run.
- Recognized uncommitted files move to `.quarantine/recovery-*/` and are rebuilt.
  Committed files with bad/missing hashes fail rather than being silently repaired.
- Unknown active files and symlinks are rejected without being moved or deleted.
- A completed compatible resume verifies saved work and returns without rerunning
  extraction, fitting, prediction or evaluation. Leftover completion markers are
  cleared only after verification.

## Limits and operator acceptance still required

- Supported execution is a local POSIX filesystem with atomic rename, file sync
  and `flock`. Direct object-store/GCS writes and Windows are not supported.
- Keep complete output directories (chunks, state, locks and committed artifacts)
  and the input feature caches. Resume verifies saved data; it still performs
  verification reads even when the workflow is complete.
- Resume requires matching relevant code, configuration, input hashes and package
  versions. Earlier implementation states/legacy baseline directories are not
  automatically upgraded. Completed legacy feature caches remain readable for a
  fresh baseline run. Moving identical data/cache roots alone is allowed.
- Saved extraction chunks pin audited physical hashes; reuse does not reread
  their source waveforms. The operator must retain an immutable audited dataset.
- Chunks are retained alongside final caches; quarantine adds storage overhead.
  Baseline execution still loads all 15 feature matrices, as before. Full-data
  CPU/RAM/runtime and persistence behavior require operator confirmation.

Operator-only acceptance after code review:

1. Run the frozen smoke subset through fresh extraction and baseline commands.
2. In separate smoke outputs, interrupt extraction after a committed chunk and
   resume. Compare arrays, ordered IDs, labels and coverage to the fresh reference.
3. Interrupt baseline execution after a model and after a prediction. Resume and
   compare IDs, probabilities within the existing reload tolerance, validation
   thresholds and metrics to the fresh reference; confirm committed files were
   reused. Evaluation/plot recovery should preserve models and predictions.
4. Re-run resume on completed outputs and confirm no artifact rewrites.
5. Verify the operator's persistence/copy-and-restore process retains all state
   and artifacts. This code does not implement GCS synchronization.
6. After smoke acceptance, run approved full rotations with `--smoke` omitted
   consistently from both commands. Preserve the frozen seed/parameters and
   primary per-lead validation threshold policy.

Submit the assigned branch as a PR to `STAG`; final integration and operator
acceptance remain with the team integrator/operator. Do not merge or push
directly to `main`.
