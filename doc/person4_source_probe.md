# Person 4: frozen-representation dataset-source probe

## Context reconciliation before implementation

The repository proposal asks how reduced-lead ECG robustness transfers across
four dataset sources and whether structured lead dropout helps. This analysis
adds the follow-up packet's diagnostic: source information accessible in frozen
representations. It does not test literal record memorization or change the
original diagnosis-classification experiment.

Sources reviewed: assigned branch archive 465d3e1cfac9be4cb85a23f309d8f2abb883e871;
C archive 634f5218469ecf1b2517ee10a5edf6aff25c0f28; repository proposal;
Follow Up Tasking.pdf; supplied Shifts Happen Midterm Report.pdf and the results
snapshot README/status tables; current methodology, source, tests and manifests.
The specifically named submitted main(5).pdf, Midterm v5 and starter-prompt
companion are not independently verified versions. The user authorized proceeding
with the supplied sources; no requirements are inferred from the absent companion.

The supplied midterm and results snapshot say seven runs completed, eighth in
progress. The later packet refers to a nine-run reporting cutoff and reports
current seed-42 production as 16/16. These are different snapshots, not evidence
that the supplied report contains nine or sixteen results. Live PR/production
state is not independently established by ZIPs.

Current code/methodology wins over stale prose. In particular, primary diagnosis
F1 uses per-lead development-validation thresholds; XGBoost has five separately
fitted lead-specific models per rotation. Neither behavior is changed here.
The old doc/person_d.md is a Transformer handoff, not this new analysis task.

## Scope, files and frozen contracts

All six patch files are NEW:

- src/analysis/__init__.py
- src/analysis/source_probe.py
- scripts/run_source_probe.py
- tests/test_source_probe.py
- tests/test_source_probe_embeddings.py
- doc/person4_source_probe.md

No existing source, models, checkpoint formats, preprocessing, labels, splits,
lead masks, training hyperparameters, seeds, result schemas or archived outputs
are edited. The new multiclass source report is separate from the diagnosis
metric/result schema. Nothing connects to GCS or the network.

Branch: feature/memorization-analysis. PR target: STAG. Person 4 is PDF Person D.
C's exact embedding implementation must be reviewed/merged and the branch rebased
on STAG before final integration. This patch does not copy C's model changes.
It can run pure saved-bundle/synthetic analysis before C merges.

## Predeclared probe protocol

Protocol canonical-development-train-to-val-v1:

1. Choose ONE selected deep checkpoint, architecture, strategy, backbone seed,
   outer held-out rotation and exact official lead condition.
2. Use all canonical B train rows from the three development sources to fit a
   fixed probe. Use all canonical B val rows for evaluation. There is no random
   resplit, alternate fold selection, subsampling, or changed source membership.
3. Never supply outer test/held-out embeddings to fitting or evaluation. Outer
   test metadata is read solely for identity/isolation validation. A four-source
   classifier pooling protected test rows is deliberately not implemented.
4. Fit StandardScaler on train embeddings only. Fit a multiclass logistic probe
   with C=1, lbfgs, max_iter=1000, tol=1e-4, intercept enabled, class_weight=None,
   supplied random_state (default 42). No tuning, validation selection or early
   stopping. Convergence warnings stop execution instead of yielding a score.
5. Evaluate once on canonical val with the fitted scaler/probe. Every source must
   occur in both partitions. Report balanced accuracy as this probe's primary
   diagnostic, plus accuracy, macro F1, confusion matrix, source counts/recalls.
6. Report uniform random-choice expected accuracy 1/K (K=3), and an actual
   constant majority-source predictor chosen ONLY from train counts. Majority
   ties use the frozen DATASETS order. No baseline is selected on val performance.

This is a conservative descriptive protocol, not a new generalization benchmark.
The backbone already trained on canonical train and checkpoint selection used
canonical val; report.json explicitly discloses both exposures. Probe val is
not wholly untouched by representation selection. Known patient IDs are checked
within dataset; there is no verified cross-source patient crosswalk, no guarantee
for unknown patients, and exact hashes do not rule out near-duplicates.
Source accuracy can reflect acquisition, population, disease/annotation mix or
training exposure. It does not prove literal memorization, spuriousness or cause.
Do not choose probe settings after viewing validation or held-out results.

## Input and provenance API

EmbeddingBundle has embeddings [N,D], record_keys and metadata. C's public
EmbeddingResult is copied by bundle_from_result. Source labels, patient IDs,
raw diagnosis and other manifest columns are NOT input features. Source targets
are joined from the authoritative manifest after extraction by exact record_key.
Bare record_id or row-position pairing is never used. Features are canonically
sorted by key for fitting and output so loader order cannot change results.

make_provenance(checkpoint_path, config_path, source_commit=...) hashes actual
files. Pass the original run's RESOLVED config.json (including runtime hashes),
not a model-only YAML file. It requires architecture, training_strategy,
holdout_dataset, seed, smoke and the model representation width. It validates
original runtime.manifest_sha256 and runtime.label_map_sha256 against the frozen
artifacts, and pins split metadata, preprocessing config and lead-mask code.
The complete original config text/hash and extraction source commit are retained.
Original production and extraction commits may differ; neither is overwritten.

Every train/val bundle in one comparison must match checkpoint/config/source
commit, architecture, strategy, seed, rotation, scope, representation, dimension,
and lead condition. Only split differs. Stale artifacts, conflicting provenance,
duplicates, partial coverage, nonfinite/complex/object features and wrong IDs fail.
Record, group, known patient and global physical-hash split boundaries are checked
independently. Current excluded records cannot be reintroduced by a subset loader.

No metadata scheme authenticates arbitrary caller-supplied arrays or proves that
claimed weights were loaded. The operator must load the named checkpoint with
its compatible model/config and verify that association. Generic saved readers
validate canonical lead-name order/count and matching provenance; they rely on
the producer for exact official combinations. bundle_from_result additionally
checks names against E's actual shared LEAD_CONFIGS. Only C/E implement masking.

CNN and Transformer dimensions need not match (defaults 256 and 128). Each probe
uses one configuration; do not concatenate embeddings from different architectures,
lead conditions or source-specific checkpoints.

## Operator-side adapter example (after C merges)

This snippet assumes model already contains the selected checkpoint's weights,
and train_loader/val_loader cover B's exact corresponding development partitions.
Start with original full-lead waveforms. C applies the official mask, requires
all modules in eval mode and never passes batch source labels to the model.

```python
from src.models.embeddings import extract_embeddings
from src.analysis.source_probe import make_provenance, bundle_from_result, save_bundle

# Supply actual operator-owned checkpoint/config files and extraction commit.
provenance = make_provenance(checkpoint_path, resolved_config_path,
                             source_commit=extraction_git_commit)
model.eval()
for split, loader in [('train', train_loader), ('val', val_loader)]:
    result = extract_embeddings(model, loader, lead_count=12)
    bundle = bundle_from_result(result, split=split, provenance=provenance)
    save_bundle(output_dir / f'{split}_12.npz', bundle)
```

Array readers/fitting do not import torch/WFDB. The C adapter requires torch and
C's module to be present for actual extraction. Extraction and fitting accumulate
arrays in RAM; budget for float64 copies/scaled arrays in addition to C's output.

## Offline fitting command and outputs

From the repository root, in the approved Python 3.12 environment:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m scripts.run_source_probe \
  --train-embeddings outputs/checkpoints/probe_inputs/train_12.npz \
  --eval-embeddings outputs/checkpoints/probe_inputs/val_12.npz \
  --output-dir outputs/checkpoints/source_probe_run --seed 42
```

Paths are examples, not production locations. The CLI gets the correct frozen
rotation through B's load_rotation using bundle metadata. It requires exact
train/val coverage. Low-level fit_source_probe accepts an injected trusted
manifest for tests/integration; callers must pass the authoritative frame.

Output directory must be NEW. Existing directories/files are not overwritten.
INCOMPLETE remains if output writing fails; there is no resume in this module.
report.json stores the protocol, provenance, train/eval key-set hashes, metrics,
all baselines/counts, scaler statistics, coefficients/intercepts, convergence
iterations, versions and analysis-code SHA256. evaluation_predictions.npz stores
stable keys, class order, targets, probabilities and predictions. Inputs/outputs
use numeric/Unicode NPZ with allow_pickle=False; no pickle estimator is persisted.
Keep these artifacts under ignored outputs/checkpoints or an operator-approved
external location. Do not add embeddings, predictions, checkpoints or raw data
to Git. The six source/test/doc files are the only patch contents.

## Verification and handoff gate

Run targeted core tests (no torch needed):

```bash
python -m unittest discover -s tests -p test_source_probe.py -v
```

Run BOTH test files, including actual C integration when its code/torch exist:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -X faulthandler -m unittest discover -s tests -p 'test_source_probe*.py' -v
```

Run the COMPLETE offline suite in the pinned environment with C integrated.
Repeat these gates on the STAG-based branch after the dependency merges:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m pytest -q --disable-socket tests
python -m scripts.qa_splits --skip-rebuild
```

### Local integration verification: 2026-11-20

Operator-reported verification used temporary integration commit ca151b9 on
verify/person4-embeddings, combining the Person 4 implementation with C's
feature/embedding-interface branch. This does not establish integration into
STAG: after the operator's latest git fetch, origin/STAG still lacks
src/models/embeddings.py.

Runtime: native macOS arm64, Python 3.12.16; repository pins installed include
NumPy 2.5.4, SciPy 1.18.1, pandas 3.1.1, scikit-learn 1.9.1, torch 2.15.0,
WFDB 4.3.1 and pytest 9.2.0. Additional verification dependencies include
XGBoost 3.4.1 and pytest-socket 0.8.1. The missing macOS OpenMP runtime was
installed in the ARM Conda environment; no baseline source change was needed.

- Targeted source-probe unittest discovery: 33 tests PASSED, zero skips.
  Both actual CNN and Transformer embedding integrations passed across all
  five official lead conditions using synthetic waveforms and checkpoints.
- Complete offline pytest suite with --disable-socket: 319 tests and 116
  subtests PASSED, 66 warnings, in 74.75 seconds; no failures.
- Read-only split QA with --skip-rebuild: overall PASS. Rebuild determinism
  was skipped by request; raw-data loader smoke was skipped because no data
  root was supplied. These two checks are not claimed as newly verified.

The original authoring environment ran the 31 core tests but lacked the neural
runtime. The operator verification above supersedes that earlier integration
and full-suite test limitation. No real-ECG source-probe extraction, production
checkpoint verification, production probe result or GCS run is claimed.

An independent audit reviewed leakage, identity, provenance, numeric/path handling
and original-file preservation. It found an original-runtime hash consistency gap,
which was fixed and covered by regression tests. Every original source/artifact
file remains byte-for-byte identical to the supplied assigned-branch ZIP.

A draft PR from feature/memorization-analysis to STAG can now be reviewed,
with an explicit dependency on C PR #21. Keep the six-file Person 4 scope; the
temporary verification merge is not part of this PR. After C's API reaches STAG,
integrate current STAG and repeat the targeted tests, complete offline suite and
read-only QA on the resulting branch before marking the PR ready. Operator-owned
real-checkpoint/ECG verification remains pending. Do not claim real
source-identifiability findings from the synthetic fixtures.

Method reference for train-only fitting of preprocessing:
https://scikit-learn.org/stable/common_pitfalls.html#data-leakage
