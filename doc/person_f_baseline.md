# Person F: handcrafted features + XGBoost baseline

## Status and scope

For the post-midterm change summary, final review and operator acceptance steps,
see [Person F resume handoff](person_f_resume_handoff.md).
Final combined verification: **425 tests plus 33 subtests passed, zero skips**,
including the synthetic extraction-to-baseline interruption/resume integration.

This implementation provides the bounded classical baseline and connects it to
the F prediction/evaluation pipeline. The final F source reports dependency-enabled
Mac verification and a real Ningbo-held-out 1,000-record smoke run. Those smoke
scores are preliminary engineering/scientific sanity evidence, not final project
results or a substitute for all four full rotations.

Stage 1/2 verification reported by the user: all 15 metrics tests passed, and
all 14 evaluation tests passed twice with the four thread limits below. Native
segmentation faults occurred without limits; the underlying cause is unconfirmed.
This patch preserves the Mac verification note already appended locally to
`doc/person_f_evaluation.md`; that file is not included or overwritten.

## Files

- `src/baselines/features.py`: fixed features, no torch/WFDB dependency.
- `src/baselines/extraction_progress.py`: synced staging, atomic artifact
  publication, workflow locks and atomic JSON progress commits.
- `src/baselines/baseline_progress.py`: baseline directory publication, strict
  state/layout checks, artifact hashing and restoration of saved result rows.
- `src/baselines/xgboost_baseline.py`: per-diagnosis fitting, hash-checked native
  model persistence, verified feature caches, raw-data extraction and orchestration.
- `scripts/run_xgboost.py`: separate extraction and fitting commands.
- `src/evaluation/results.py`: accepts architecture=xgboost ONLY with
  training_strategy=baseline; existing deep-model contracts are unchanged.
- `tests/test_xgboost_baseline.py`: feature/safeguard/orchestration tests plus
  dependency integration tests that skip explicitly when unavailable.
- `tests/test_xgboost_extraction_progress.py`: incremental extraction and
  interruption/corruption checks using small synthetic waveform fixtures.
- `tests/test_xgboost_extraction_resume.py`: extraction recovery, compatibility,
  no-op completion, quarantine and process-lifetime lock tests.
- `tests/test_xgboost_baseline_resume.py`: baseline stage recovery, compatibility,
  no-op completion, input/artifact/metadata rejection and native XGBoost resume.
- This handoff.

No A/B/C/D/E source, frozen artifacts, Stage 1 metrics, shared masks, training
configuration or production gate is modified. This is a separate classical
baseline, not a seventeenth deep-training configuration.

## Post-midterm incremental extraction and resume (Steps 4 through 6)

Fresh extraction now commits small chunks before assembling the public caches.
The default is 256 records per chunk; `extract --chunk-size N` changes storage
granularity only. Each chunk holds all five lead conditions, ordered identities,
physical waveform hashes, labels/masks and provenance. Publication uses staged,
verified, synced files and atomic renames on the same local filesystem. A separate
atomic `progress.json` records hashes only after publication succeeds.

Extraction working buffers scale with chunk size. Final assembly builds one
split/lead feature matrix at a time; the existing cache reader also materializes
arrays for validation. It avoids retaining all five lead matrices throughout
extraction. It still produces the existing 15 root-level NPZ files and `cache.json` with unchanged
public fields, feature math and cache metadata. Durable chunks remain under
`chunks/`; completed final artifacts have hashes in `progress.json`.

The baseline reader checks new-style completion state and final artifact hashes
before fitting; legacy complete caches retain their existing validation path.
An interrupted run keeps `INCOMPLETE`, committed chunks and progress. Failed
temporary writes remain under `.staging/` and cannot count as completed work.
Explicit extraction resume is now implemented as described below. Existing output
directories still fail without `--resume`. Do not remove markers or edit progress
to make interrupted output usable. No production ECG execution is claimed here.

These durability guarantees target local filesystems with atomic rename and
file sync and POSIX `flock` support, not direct object-store writes or Windows.
Directory syncing is used where supported. Both fresh and resumed extraction
hold an OS-managed exclusive lock in `.extraction.lock`; a competing writer
fails before changing output. Process exit releases the lock automatically.
Do not delete the lock file to recover a run.
See `doc/xgboost_resume_contract.md` for the full state contract.

Step 4 verification (2026-11-17): the complete offline suite passed with
**287 tests plus 33 subtests, zero skips**. The 20 new extraction-progress checks
cover exact features across chunk sizes, preserved labels/identity, interrupted
reads/writes/state commits/final assembly, corruption, invalid chunk sizes and
existing-directory refusal. They use synthetic waveforms; no production ECG run
was performed. Command from the repository root, using the project environment:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m pytest -q -p no:cacheprovider --disable-socket tests
```

### Resume feature extraction

Repeat the original extraction command with `--resume`, using the same holdout,
smoke/full setting and chunk size. For the default 256-record Ningbo smoke run:

```bash
python -m scripts.run_xgboost extract \
  --holdout Ningbo --smoke --data-root "$ECG_DATA_ROOT" \
  --output-dir outputs/checkpoints/xgb_features_Ningbo_smoke \
  --chunk-size 256 --resume
```

Resume requires the original compatible code, effective preprocessing, frozen
split/label artifacts and recorded dependency versions. A moved raw-data root
alone does not invalidate state. Committed raw records are not reread: their
audited physical hashes and saved chunk bytes are pinned; newly processed records
still undergo the existing waveform hash verification. The operator must keep
the audited source collection immutable and retain the entire extraction output,
including chunks, progress and lock file, for resume validation.

Before making changes, resume validates the state schema, provenance, exact
ordered chunk prefix, committed hashes, identities, labels/masks and any completed
final caches. Missing/corrupt committed files or incompatible state fail loudly
and are not silently repaired. Unknown active files and symlinks are rejected
without moving them. Legacy caches and directories created by older extraction
code cannot be silently adopted into the new resume workflow; use a fresh output
when their lock or provenance does not match.

Recognized files that were written but never committed in progress are moved
into `.quarantine/recovery-*/` with their bytes preserved. They are recomputed;
their existence is not evidence of completion. Interrupted staging and atomic
JSON temporary files are handled the same way. Quarantine is reported and never
used as a feature source. A further interruption during quarantine is recoverable.

Extraction then loads only uncommitted records. If chunks are already complete,
it assembles only missing final archives without opening waveforms. A fully
completed compatible directory is verified and returned without rewriting its
files. If completion was committed just before a crash, resume clears the
leftover `INCOMPLETE` marker after validation. Missing markers on incomplete state
are restored before continuing; removing a marker cannot bypass state checks.

This command resumes extraction only. Baseline fitting/prediction/evaluation
uses the separate `run --resume` command below.

Step 5 verification (2026-11-17): **356 tests plus 33 subtests passed, zero skips**
in the complete offline suite using the command above. The 69 new resume tests
cover interruption boundaries, unchanged committed artifacts, exact resumed vs.
uninterrupted feature arrays, malformed/stale/missing state, wrong identities and
labels, changed inputs/settings, quarantine and interrupted quarantine, both
completion-marker windows, CLI argument forwarding, writer exclusion and lock
release after process termination. Existing Step 4 and baseline/evaluation
regressions also pass. These are local synthetic checks, not production ECG or
GCS verification.

### Resume baseline fitting, predictions and evaluation

Repeat the original baseline command with `--resume`, preserving the seed,
holdout, smoke/full coverage, feature-cache contents and threshold policy:

```bash
python -m scripts.run_xgboost run \
  --holdout Ningbo --smoke --seed 42 \
  --feature-dir outputs/checkpoints/xgb_features_Ningbo_smoke \
  --output-dir outputs/checkpoints/xgb_Ningbo_smoke \
  --threshold-policy per-lead --resume
```

Without `--resume`, an existing output directory is still rejected. A resumable
run has `progress.json` (`workflow=xgboost-baseline`), `.baseline.lock`, and an
`INCOMPLETE` marker until finalization. The progress state records an ordered
prefix of 17 work units:

1. Five lead-specific model bundles, in 12/6/4/3/2 order.
2. One shared identity unit: `models/index.json` and `config.json`.
3. Ten matching-lead prediction files: validation first, then held-out test.
4. One complete evaluation directory: CSV, provenance JSON and robustness PNG.

A model unit is committed after native save/load, all bundle-file hashes and
the existing training-prediction reload check pass. Resume reloads committed
models; an interrupted fit restarts its entire uncommitted lead bundle, including
all of its diagnosis models. There is no checkpoint inside a boosting iteration.
Training data alone reach `fit`; the fixed parameters, single-class fallback,
seed and threshold policy are preserved.

The index/config unit pins all five bundles before prediction generation. Its
JSON fields retain their existing schema and use stable key ordering so a
restart before identity publication does not change experiment identity merely
because state was read from JSON. Committed predictions are validated against
the same experiment, split, labels/masks and authoritative record identities,
then reused without recomputing scores.

Evaluation and plotting run in a staging directory and publish together. A
failure in either retries that final stage without refitting models or rewriting
committed predictions. Evaluation reuse verifies hashes, JSON provenance, CSV
schema/metric coverage and row identity, validation-derived thresholds and PNG
integrity. Both fresh and already-complete calls return the existing result-row
list interface. A completed compatible resume validates artifacts without
fitting, predicting, evaluating or rewriting them.

Before any output recovery changes, resume validates all input-cache contents,
record membership, state coverage, committed artifacts and scientific provenance.
The state pins all 15 input-cache hashes plus cache metadata, code/config hashes,
parameters, seed, threshold policy and numerical/evaluation dependency versions.
Input hashes are also rechecked before final completion. Moving an identical
feature-cache directory alone is allowed; absolute input paths are not stored.
Keep the input feature caches for resume validation, even after fitting finishes.

Recognized but uncommitted model directories, identity files, prediction files
and evaluation/staging directories are preserved under `.quarantine/recovery-*/`
and rebuilt. Missing/corrupt committed files, incompatible state and unknown
active files fail without output mutation. Baseline writers use the same
OS-managed locking/recovery rules as extraction, with `.baseline.lock`. A stale
lock file is not a live lock and must not be deleted to recover a run.

Legacy baseline directories without recognized state are not adopted. Resume
requires compatible implementation hashes and package versions: states from
earlier implementation revisions may require a fresh output. Completed legacy
feature caches remain supported as inputs to a fresh baseline run. The scientific
feature recipe, model parameters, result schema and threshold rules are unchanged.

Operator real-data acceptance remains to be run after review: use the frozen
smoke subset, interrupt after a committed model and after a prediction, resume,
then compare record coverage, probabilities, thresholds and metrics to a fresh
smoke reference. Confirm committed files were reused, then use matching full-data
commands for the approved production rotations. Portable code/tests make no
production GCS access or credentials assumptions.

Step 6 verification (2026-11-17): **424 tests plus 33 subtests passed, zero skips**
in the complete offline suite using the command above. The 68 new baseline-resume
tests exercise every stage boundary, fit/save/prediction/evaluation/plot failures,
committed-file reuse, missing/corrupt/incompatible state, semantic metadata checks,
quarantine, completion/marker recovery, locking, CLI flags and portable cache
relocation. A native XGBoost integration test confirms resumed/fresh prediction
equivalence within the existing reload tolerance. Most fault-injection tests use
an explicit stub classifier with synthetic cached features/labels; they prove
orchestration behavior, not ECG model performance. The existing actual XGBoost
smoke-membership fit/reload test and extraction/evaluation regressions also pass.
No production ECG baseline execution or GCS verification was performed.

## Fixed feature recipe

Use A's existing scaling, centering, valid-time mask and canonical lead order.
Ten features per lead, 120 total:

1. Population standard deviation.
2. Root mean square.
3. Interquartile range (75th minus 25th percentile).
4. Fifth percentile.
5. Ninety-fifth percentile.
6. Mean absolute adjacent-sample difference.
7. Numeric sign-change fraction over adjacent samples; +0.0 and -0.0 both count as nonnegative.
8. Relative spectral power in [0.5,5) Hz.
9. Relative spectral power in [5,15) Hz.
10. Relative spectral power in [15,40] Hz.

Spectra use mean-removed valid samples, a Hann window and squared rFFT magnitude,
divided by total positive-frequency power through Nyquist. Zero energy maps to
zero power features. Padding contributes to none of these statistics. Band powers
are simple fixed summaries, not clinical intervals or a calibrated PSD estimate.
No record ID, source/dataset identity, raw diagnosis field, patient ID or explicit
record-length feature enters the predictor. Feature choices are fixed before
held-out evaluation. There is no learned scaler/imputer or cross-record feature
normalization. Feature extraction is deterministic and per-record.

The final proposal-matched baseline fits a separate model for each standardized
12/6/4/3/2 lead condition. E's official shared mask is applied before feature
extraction for train, validation, and test at the matching lead count. The feature
dimension stays 120 and dropped channels contribute zero feature blocks. There is
no baseline lead-dropout training or privately redefined lead mask: each XGBoost
model is trained and evaluated at one fixed lead configuration.

## Fitting and single-class handling

One XGBClassifier per frozen label; train only observed training labels.
Fixed defaults: 100 trees, depth 3, learning rate 0.05, min child weight 1,
subsample/column fraction 1, L2=1, L1=0, hist trees, binary logistic objective,
logloss evaluation setting, one worker/thread, supplied seed (default 42).
There is no early stopping or hyperparameter search. Validation is reserved for
F1 thresholds, under the explicit team-selected shared-12/per-lead policy.
Held-out data is never supplied to fit or used to choose features/settings.

A training label with only zeros/ones becomes that constant probability, with
counts and fallback explicitly recorded in the bundle/config. A diagnosis with
no observed training labels raises an error. Rank metrics still follow Stage 1's
explicit undefined-class policy. The full frozen rotations have audited support;
constant fallback is primarily an edge-case safeguard, not synthetic evidence
of useful discrimination.

Models save as XGBoost JSON plus bundle.json with model hashes, feature recipe
and code hash, label order, support, package version and passed hyperparameters.
Reload verifies these artifacts. The pipeline checks prediction equality before
and after reload on training features. The experiment checkpoint hash is the
bundle hash, transitively pinning its constituent model files. Config is stored
separately with its hash; no pickle files are used.

API reference used for the native save/load and n_jobs interfaces:
https://xgboost.readthedocs.io/en/stable/python/python_api.html

## Step 1: install patch and run synthetic tests

Extract `Person-F-baseline.zip` in the repository root on the existing Person F
branch. If dependencies are missing, the two actual dependency tests skip and
say which packages are unavailable. Do not count those skips as integration passes.
Existing project dependencies are NumPy, pandas, scikit-learn, matplotlib,
PyTorch and WFDB. XGBoost >=1.7 is additionally required for actual tree fitting.
Check the current environment before installing or upgrading packages.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -X faulthandler -m unittest discover -s tests -p test_xgboost_baseline.py -v
```

The actual XGBoost test trains/reloads models on SYNTHETIC feature arrays with B's
real smoke memberships/labels, then exercises all ten prediction files, metrics
and figure output. The A/E adapter test uses a SYNTHETIC waveform loader with E's
real shared masks. Neither test reads raw ECG records or demonstrates model
performance. They run in separate child processes, mirroring separate production
extract/run commands; a native crash is captured as a test failure.

Rerun the existing `test_evaluation.py` and `test_metrics.py` suites using the
same four thread limits because F's metadata validator now also accepts the
separate baseline pair. These tests are not replaced by the baseline suite.

## Step 2: actual raw ECG extraction (after data access is confirmed)

Do not run the command literally with DATA_ROOT: substitute the actual root
containing A's relative_header paths. Use the existing four datasets, not new
copies inside GitHub. Start with B's saved smoke subset, not a new random subset.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -X faulthandler -m scripts.run_xgboost extract \
  --holdout Ningbo --smoke \
  --data-root /actual/path/to/DATA_ROOT \
  --output-dir outputs/checkpoints/xgb_features_Ningbo_smoke
```

This is the raw-data-dependent step and must be verified with A/B's data access.
Each record loads once through A's ECGDataset, with raw hash verification enabled.
No malformed record is silently skipped. Extraction writes 15 safe NPZ caches:
train/val/test at each of the five lead configurations. Every cache pins B's split/labels, A's
config and loader/preprocessor code, feature recipe/code, split, lead count and
record IDs. Exact membership/labels/masks are revalidated before training.
Incomplete directories keep an INCOMPLETE marker and cannot be used for fitting.
A failed extraction retains committed chunks and progress; use the explicit
resume command above after resolving its interruption. It is never silently
overwritten. Raw hash checks can be slower but are retained here.

## Step 3: fixed baseline fit and verified evaluation

The primary policy is frozen to per-lead validation thresholds. `shared-12` may be
run only as an explicitly labeled sensitivity analysis and must not replace the
primary result.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -X faulthandler -m scripts.run_xgboost run \
  --holdout Ningbo --smoke --seed 42 \
  --feature-dir outputs/checkpoints/xgb_features_Ningbo_smoke \
  --output-dir outputs/checkpoints/xgb_Ningbo_smoke \
  --threshold-policy per-lead
```

Extraction and fitting are separate processes. The fitting command imports
XGBoost lazily and does not load PyTorch or WFDB. Test/validation cache identity
and coverage are checked before fitting to fail early, but their scores/labels
are not supplied to fit or any model-selection procedure.

Outputs: model/ native JSONs + bundle, resolved config.json, ten record-level
prediction NPZs, evaluation/results.csv, evaluation/evaluation.json and the
AUROC-vs-leads figure. Results use architecture=xgboost and strategy=baseline,
with the integrated self-describing F result schema. Keep JSON provenance with CSVs.
A completed run removes its INCOMPLETE marker; interrupted runs remain marked.

All example outputs are under outputs/checkpoints, which the existing repository
ignore rules exclude. Do not commit feature caches, model files, raw ECGs or
prediction artifacts. Only commit the six patch source/documentation files.

To run another frozen rotation, pass its exact dataset name and separate paths.
To use full frozen data after the smoke gate, omit --smoke consistently in BOTH
commands. Never mix smoke caches/predictions with full coverage.

## Verification and audit

Authoring baseline suite: 13 passed, 2 dependency tests skipped (XGBoost and
PyTorch/WFDB unavailable). XGBoost installation was attempted but the runtime's
package source supplied no distribution. Actual tree fit/reload and actual
loader/mask adapter integration are therefore NOT verified here.

Stage 1/2 regressions in this runtime: metrics 14 passed/1 PyTorch skip;
evaluation 13 passed/1 PyTorch skip. The separate Mac passes reported above
precede this metadata-extension patch and must be rerun after installation.
No full-repository pass, real ECG extraction, production training or reportable
pilot score is claimed.

A stub classifier is used ONLY in orchestration tests to record the arrays sent
to fit and prove validation/test marker rows are excluded. That is not an actual
XGBoost test or accuracy result. Additional checks cover known feature values,
frequency-band placement, padding invariance, dropped-channel zeros, malformed
inputs, label masking, constant fallback, reload, hash tampering, shuffled keys,
stale/incomplete caches and CLI help without raw data.

The separate code audit checked split identity/isolation, labels/masks/shapes,
held-out tuning, padding, finite values, cache and model provenance, fixed
feature dimensions, mask reuse and accidental non-F changes. Existing deep
models, E's trainer, production gate and frozen artifacts remain unchanged.

Remaining acceptance steps: Mac dependency tests, metrics/evaluation regression,
A's real data access, raw smoke extraction, real baseline fit/reload/evaluation,
then matching real deep-model pilot predictions and final integration/report.


## Signed-zero and reload fix after Mac integration failures

The first dependency-enabled Mac run exposed two issues, now corrected:

- Multiplying negative samples by E's zero lead mask yields -0.0. signbit treated
  these as negative, producing false crossings in dropped leads. The crossing
  feature now compares sample < 0, treating both zero representations identically.
  A regression explicitly constructs zeros by multiplication, as the shared mask
  does. Feature recipe is bumped to waveform-summary-v1.1; code hashes also change.
- The original 1e-7 absolute reload check rejected a measured maximum probability
  difference of 1.1920929e-7 on the Mac. The check now allows at most four float32
  epsilon units (~4.768e-7), with rtol=0, and still rejects wrong shapes,
  nonfinite/out-of-range scores and larger differences. A regression verifies
  both acceptance of float32 roundoff and rejection of a 1e-4 change. Run config
  records the bound and measured maximum reload error.

Existing feature caches/models from the old recipe fail provenance validation;
regenerate them rather than bypassing their hashes. No real extraction had been
reported at the time of this fix. Fixed model hyperparameters, frozen splits,
label map, shared masks and F1 threshold policies remain unchanged.

Fix authoring runtime: baseline suite has 17 tests: 15 pass, 2 actual dependency
integration tests skip because XGBoost/PyTorch/WFDB remain unavailable here.
The signed-zero failure is reproduced with NumPy multiplication and corrected.
The actual Mac XGBoost/loader tests must be rerun to verify both reported failures.
The pandas numexpr/bottleneck warnings are separate from the assertion failures;
this patch neither installs nor upgrades packages.

## Mac verification update

After the signed-zero and reload-tolerance fixes, all 17 baseline tests,
15 metrics tests and 14 evaluation tests passed with no skips.
Tests used OMP_NUM_THREADS=1, MKL_NUM_THREADS=1,
OPENBLAS_NUM_THREADS=1 and VECLIB_MAXIMUM_THREADS=1.
Actual XGBoost fit/reload and the synthetic loader/mask adapter passed.
Real raw-ECG extraction and pilot evaluation remain pending.

## Real-data smoke verification: Ningbo held out

Completed feature extraction with waveform-hash verification for B's frozen
1,000-record smoke split: 700 train, 150 validation, 150 held-out test.
Historical pre-freeze smoke: XGBoost trained on 12-lead training features only,
seed 42, then evaluated at 12/6/4/3/2 leads with shared-12 thresholds. This smoke
predates the final methodology freeze and is retained only as engineering history;
it is not the final proposal-matched baseline design.

| Leads | Macro AUROC | Macro AUPRC | Macro F1 | Delta AUROC |
|---:|---:|---:|---:|---:|
| 12 | 0.7619 | 0.4797 | 0.4367 | 0.0000 |
| 6 | 0.6944 | 0.3612 | 0.2848 | -0.0675 |
| 4 | 0.6997 | 0.4255 | 0.2939 | -0.0621 |
| 3 | 0.6796 | 0.4274 | 0.2322 | -0.0822 |
| 2 | 0.6215 | 0.3487 | 0.2713 | -0.1404 |

All four AUROC classes were valid. Test positives:
NSR=27, SB=56, STach=23, TAb=23; 150 observations per diagnosis.

Artifacts: outputs/checkpoints/xgb_Ningbo_smoke/
Keep generated features, models and record-level predictions out of Git.
These are preliminary single-seed, single-rotation smoke results.
Full baseline experiments and real CNN/Transformer evaluation remain pending.


## Integration audit note

The controlled integration adds explicit `record_id` and `dataset_id`
provenance to prediction files and baseline feature caches so they match the
shared evaluation contract and authoritative split manifests end to end. It also
adds explicit evaluation-split / threshold / checkpoint / config provenance to
each result row.

Because this changes the cache/archive schema relative to F's source branch,
feature caches and saved predictions generated before this integration should be
regenerated rather than bypassing validation. The numerical Ningbo smoke results
above remain historical evidence from Person F's frozen source SHA; the exact
integrated head requires its own code/CI verification before merge and real-data
re-execution only where the final integration changes affect runtime artifacts.


## Final methodology freeze (2026-11-12)

The project proposal explicitly specifies a feature-based XGBoost baseline
separately for each held-out-dataset rotation and lead configuration. Production
therefore uses 20 independently fitted baselines (4 rotations x 5 lead counts).
Each lead-L model fits only train_L features and is evaluated with matching-L
validation/test features. Primary F1 thresholds are per-lead and selected from
matching development validation only. See `doc/final_methodology.md`.
