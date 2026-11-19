# Paired bootstrap analysis (post-midterm Person B)

Owner: post-midterm Person B (`feature/bootstrap-analysis`). This is not the
pre-midterm "Person B" labels/splits work described in `README.md` and
`doc/B_process.md`.

This module adds paired uncertainty estimates to matched held-out prediction
sets. It is **analysis only**. It does not train, fit thresholds, change
`results.csv`, or change any frozen methodology, hyperparameter, split, label
or checkpoint contract.

Code: `src/evaluation/bootstrap.py`, `scripts/bootstrap_compare.py`.
Tests: `tests/test_bootstrap.py`.

## 1. Decisions and assumptions log

Each entry gives the decision, the reason for it, and its source. The handoff
conflict rule applies: current code/tests/configs/manifests > Follow-Up
Tasking handoff > midterm report > proposal.

| # | Decision / assumption | Rationale | Source |
|---|---|---|---|
| D1 | "Person 2" in the request means post-midterm **Person B** (paired bootstrap). | Second entry in the handoff's A–F assignment map. | Assumption from user brief |
| D2 | Scope is `architecture`, `strategy`, and `lead` paired comparisons. XGBoost-vs-deep and F1 are out of scope. | Issue #15 explicitly targets architecture/strategy differences and requires reduced-lead plus standard-vs-structured comparisons. The two frozen deep architectures share held-out records and can be paired. | Current task issue #15 |
| D3 | Resampling is a **group-level cluster bootstrap** over the manifest `group_id` of the held-out test rows. A record with an empty `group_id` is its own cluster. Nothing else is offered, so there is no resampling-unit flag. | Repeat PTB-XL patients and exact-duplicate waveforms are correlated. Full PTB-XL test has 21,836 records in 18,867 groups, with 2,141 multi-record groups of up to 10 records. Georgia has 91 multi-record groups, Chapman-Shaoxing 13 and Ningbo 3. All smoke manifests are singleton-only. | Post-task audit/design choice; frozen grouping semantics |
| D4 | Bundles are paired by `record_key` only. Both are aligned to the frozen rotation manifest with `results.align_predictions`, then the record keys, labels and masks are compared explicitly. Labels always come from the manifest. | The handoff says never to pair by row position. Reusing the evaluator's alignment gives one definition of identity. | Handoff; `src/evaluation/results.py` |
| D5 | Only `split == 'test'` bundles are accepted. Validation bundles are rejected. | The bootstrap reports held-out uncertainty and never feeds model, threshold or hyperparameter selection. | Handoff guardrail; `doc/final_methodology.md` §1 |
| D6 | Metrics are macro and per-diagnosis **AUROC and AUPRC**, computed by the unchanged `metrics.compute_metrics`. F1 is excluded. | F1 depends on validation thresholds. Excluding it guarantees that the bootstrap cannot touch the threshold policy. | Handoff ("do not change threshold policy") |
| D7 | `delta = candidate − reference`. For `architecture` that is Transformer − ResCNN; for `strategy` it is structured − standard; for `lead` it is metric_L − metric_12, so a negative lead delta means degradation. | Lead AUROC matches `robustness.delta_auroc` and the raw result files. The midterm report's positive "12-to-L drop" is the negative of the lead delta; see §4. | Code over prose |
| D8 | Roles are fixed by metadata. A wrong orientation raises instead of being silently swapped. | The handoff asks that incompatible inputs fail loudly. Fixed roles make every delta's sign unambiguous. | Handoff |
| D9 | The RNG is `numpy.random.PCG64(seed)`. `seed` is a required, explicit non-negative int; bool is rejected and there is no default. Each replicate is one sequential draw of `n_resample_units` clusters. The bootstrap seed is separate from the experiment seed, and both are recorded. | Fixed-seed reproducibility, independent of memory or chunking. Comparisons on the same held-out set with the same seed reuse identical resamples (common random numbers). | Handoff |
| D10 | Intervals are percentile intervals, `numpy.quantile(..., method='linear')`. Defaults are α = 0.05 and `n_bootstrap = 2000`. The output has no p-values or significance flags. | A simple, transparent interval. Avoids overstating results as hypothesis tests. | Handoff ("do not overstate") |
| D11 | Undefined replicates raise by default. A macro value counts only when all K labels are defined in that replicate. `allow_degenerate=True` drops undefined replicates and reports `n_valid_replicates` on each row. A metric that is undefined on the full held-out set always raises. | `compute_metrics` averages macro over defined labels only. Mixing replicates with different denominators would bias the interval. | `src/evaluation/metrics.py` NaN policy |
| D12 | The point estimate is the full-sample metric. It is guaranteed equal to the frozen evaluator's `results.csv` value, and a test enforces this. | One source of truth for reported numbers. | Consistency |
| D13 | Intervals cover test-sample variability for **fixed** models only. They exclude training-seed variance, never pool seeds (a seed mismatch is rejected), and are not adjusted for multiple comparisons. | Seed 42 and seed 43 each have the complete 16-run matrix; seed 44 has the planned 8-run PTB-XL/Ningbo follow-up. Bootstrap comparisons remain within one experiment seed. | Current run status; handoff |
| D14 | Output goes to new files only: `bootstrap.csv` and `bootstrap.json` in a new directory that is never overwritten. The `results.csv` schema is untouched. | Same guarantee as `evaluate_files`. | Handoff guardrail |
| D15 | `n_bootstrap` must be ≥ 100 (`MIN_BOOTSTRAP`). | Fewer replicates cannot support a 95% percentile interval. | Implementation |
| D16 | Fewer than 2 valid replicates always raises, even with `allow_degenerate=True`. | `delta_se` needs at least two values. | Implementation |
| D17 | The CLI exits 1 with `error: ...` on rejected inputs. argparse errors, such as a missing `--seed`, exit 2. Neither case creates an output directory. | Readable operator failures. | Implementation |
| D18 | `group_id` and fallback record keys are namespaced internally (`group:` / `record:`). | A record's own key can never collide with another record's group label. | Implementation |

## 2. Stale or conflicting statements found during reconciliation (flagged, not changed)

1. The handoff says "Midterm v5 says 9/16 core runs at its cutoff". The
   midterm PDF supplied with this task says **7 complete and the 8th in
   progress** (abstract, §3.3) and "the remaining nine runs" (§5). The supplied
   file is also not named `_v5`, so confirm the version. Current post-midterm
   status is 16/16 for seed 42, 16/16 for seed 43, and the planned 8/8
   PTB-XL/Ningbo follow-up for seed 44.
2. `README.md` still says "the committed production-hyperparameter file
   remains explicitly `unfrozen`". `doc/final_integration_checklist.md` still
   leaves the hyperparameter-freeze and production-run items unchecked.
   `configs/production_hparams.json` says `"status": "frozen"`. These files are
   outside Person B's scope and are left for the operator to update.
3. The midterm report presents reduced-lead degradation as a positive "12-to-L
   drop". The code and this module store AUROC_L − AUROC_12 (D7).
4. The companion file `Shift_Happens_PostMidterm_LLM_Starter_Prompts_v2.md`
   named in the handoff was not available during this work.

## 3. Interface

```python
from src.evaluation.bootstrap import paired_bootstrap, write_bootstrap

result = paired_bootstrap(reference_npz, candidate_npz, kind='strategy',  # architecture/strategy/lead
                          seed=2026, n_bootstrap=2000, alpha=0.05,
                          allow_degenerate=False)          # nothing is written yet
rows = write_bootstrap(result, 'outputs/metrics/bootstrap/<name>')    # new dir only
```

```sh
python -m scripts.bootstrap_compare architecture \
    --reference RUN_RESCNN/predictions/test_2.npz --candidate RUN_TRANSFORMER/predictions/test_2.npz \
    --seed 2026 --output-dir OUT/architecture_standard_PTB-XL_2
python -m scripts.bootstrap_compare strategy \
    --reference RUN_STD/predictions/test_2.npz --candidate RUN_STRUCT/predictions/test_2.npz \
    --seed 2026 --output-dir OUT/strategy_rescnn_PTB-XL_2
python -m scripts.bootstrap_compare lead \
    --reference RUN/predictions/test_12.npz --candidate RUN/predictions/test_2.npz \
    --seed 2026 --output-dir OUT/lead_rescnn_standard_PTB-XL_2
```

Compatibility rules. Any violation raises `ValueError` and writes nothing.

| | `architecture` | `strategy` | `lead` |
|---|---|---|---|
| Split | both `test` | both `test` | both `test` |
| Reference | `architecture == 'rescnn'` | `training_strategy == 'standard'` | `lead_count == 12` |
| Candidate | `architecture == 'waveform_transformer'` | `training_strategy == 'structured_lead_dropout'` | `lead_count` in 6/4/3/2 |
| Must match | strategy, held-out dataset, seed, smoke flag, lead count, shared run settings/code provenance | architecture (not `xgboost`), held-out dataset, seed, smoke flag, lead count, resolved run config except strategy | the whole experiment record: architecture, strategy, held-out dataset, seed, smoke flag, checkpoint/config hash and config text |
| Expected differences | architecture/model config and **exact frozen architecture-specific LR**; model config must equal the checked-in architecture YAML | training strategy | lead count |
| Must differ | checkpoint hash | checkpoint hash | lead count |
| Records | exactly the manifest test rows, with identical labels and masks after alignment | same | same |

## 4. Output schema

`bootstrap.csv` has one row per scope (4 diagnoses + `macro`) × metric
(`auroc`, `auprc`), giving 10 rows. Column order is `BOOTSTRAP_COLUMNS`:

| Column | Meaning |
|---|---|
| `comparison_kind` | `architecture`, `strategy`, or `lead` |
| `held_out_dataset`, `evaluation_split` | rotation; always `test` |
| `diagnosis`, `metric` | `y_NSR`/`y_SB`/`y_STach`/`y_TAb`/`macro`; `auroc`/`auprc` |
| `reference_*`, `candidate_*` | `architecture`, `training_strategy`, `lead_count`, `checkpoint_sha256` of each side |
| `reference_value`, `candidate_value` | full-sample point estimates, equal to `results.csv` |
| `delta` | `candidate_value − reference_value` |
| `*_ci_low`, `*_ci_high` | percentile interval for the reference, the candidate and the paired delta |
| `delta_se` | bootstrap standard deviation of the paired delta (ddof = 1) |
| `n_records`, `n_resample_units` | held-out records and clusters |
| `n_bootstrap`, `n_valid_replicates` | requested and used replicates |
| `ci_level`, `ci_method`, `resample_unit` | e.g. `0.95`, `percentile`, `group` |
| `bootstrap_seed`, `experiment_seed` | RNG seed and the run seed (42) |

`bootstrap.json` records the provenance:

- the kind and sign convention;
- for each input: role, file name, sha256, lead count and full experiment metadata;
- the rotation manifest sha256 and `label_map.json` sha256;
- SHA256 hashes of the bootstrap, metric, and prediction-alignment implementation files;
- SHA256 hashes of both frozen architecture YAMLs and `production_hparams.json`;
- the label order and the resampling-unit definition;
- RNG, interval and validity rules;
- numpy and scikit-learn versions;
- a fixed `interpretation` statement.

Mapping to the midterm report's wording:

- architecture contrast = `delta = metric(Transformer) − metric(ResCNN)` at matched strategy/lead/rotation/seed;
- "2L gain" = `delta` of a `strategy` comparison at `lead_count = 2`;
- "12-to-L drop" = `−delta` of a `lead` comparison.

## 5. Interpretation limits

- The intervals describe how much a metric or paired difference would move
  under resampling of the held-out test records, **for the fixed trained
  checkpoints**.
- They do not include training randomness. Independent training seeds can differ
  by more than these intervals suggest.
- They are not adjusted for the 144 paired comparisons in one complete experiment-seed matrix.
  Do not read "the interval excludes 0" as a significance test, and do not
  describe any result as causal.
- Held-out datasets differ in prevalence and annotation practice (see
  `manifests/qa/prior_shift.csv`). An interval for one rotation says nothing
  about another rotation.

## 6. Synthetic example (no real data)

`tests/test_bootstrap.py` builds the full example. It writes synthetic
probabilities for the frozen Ningbo **smoke** test rows with
`results.save_predictions`, for a `standard` and a `structured_lead_dropout`
experiment, and then runs:

```sh
python -m pytest -q tests/test_bootstrap.py
```

Actual CLI output for one strategy comparison at 2 leads, using the test
fixture's `std/` and `struct/` bundles (150 smoke records, `--seed 2026
--n-bootstrap 100`). The values come from synthetic probabilities and mean
nothing scientifically:

```
$ python -m scripts.bootstrap_compare strategy --reference std/predictions/test_2.npz \
    --candidate struct/predictions/test_2.npz --seed 2026 --n-bootstrap 100 --output-dir out_strategy_2
macro auroc: reference 0.6121 candidate 0.9596 delta +0.3475 [95% CI +0.2798, +0.4033]
macro auprc: reference 0.3569 candidate 0.8874 delta +0.5304 [95% CI +0.4474, +0.5898]
```

## 7. Operator real-data steps (not run by Person B)

The bundles are the `predictions/test_<L>.npz` files that each production run
writes under its `--output-dir` (`scripts/train.py`).

1. Use the exact commit that produced the run and record it.
2. For each run, confirm that the input sha256 values in `bootstrap.json`
   appear in that run's `evaluation/evaluation.json` `prediction_files`.
3. For one complete experiment seed, run the architecture comparisons: 2 strategies ×
   4 held-out datasets × 5 leads = 40.
4. Run the strategy comparisons: 2 architectures × 4 held-out datasets × 5 leads = 40.
5. Run the lead comparisons: 16 runs × 4 reduced leads = 64. A complete seed therefore
   has 144 paired comparisons. Run seed 42 and seed 43 separately; do not pool them.
   Seed 44 supports the corresponding PTB-XL/Ningbo subset (72 comparisons).
6. Keep the **bootstrap** `--seed` fixed across the whole matrix so every comparison
   on a held-out set shares its resamples. This is separate from the experiment seed.

```sh
SEED=2026
for held in PTB-XL Georgia Chapman-Shaoxing Ningbo; do
  for strategy in standard structured_lead_dropout; do
    RES=RUNS/rescnn_${strategy}_${held}; TF=RUNS/waveform_transformer_${strategy}_${held}
    for L in 12 6 4 3 2; do
      python -m scripts.bootstrap_compare architecture --seed $SEED \
        --reference $RES/predictions/test_$L.npz --candidate $TF/predictions/test_$L.npz \
        --output-dir OUT/architecture_${strategy}_${held}_$L
    done
  done
done
for arch in rescnn waveform_transformer; do
  for held in PTB-XL Georgia Chapman-Shaoxing Ningbo; do
    STD=RUNS/${arch}_standard_${held}; STRUCT=RUNS/${arch}_structured_lead_dropout_${held}
    for L in 12 6 4 3 2; do
      python -m scripts.bootstrap_compare strategy --seed $SEED \
        --reference $STD/predictions/test_$L.npz --candidate $STRUCT/predictions/test_$L.npz \
        --output-dir OUT/strategy_${arch}_${held}_$L
    done
    for RUN in $STD $STRUCT; do
      for L in 6 4 3 2; do
        python -m scripts.bootstrap_compare lead --seed $SEED \
          --reference $RUN/predictions/test_12.npz --candidate $RUN/predictions/test_$L.npz \
          --output-dir OUT/lead_$(basename $RUN)_$L
      done
    done
  done
done
```

`RUNS/<arch>_<strategy>_<held-out>` is a placeholder for the operator's real
run directories. Measured cost on one CPU thread at `n_bootstrap = 2000` is
about 250 s per Ningbo comparison (33,256 records) and scales roughly linearly
with record count. There are 144 comparisons per complete experiment seed after
including architecture contrasts. Comparisons are independent, so they can run
as parallel processes; actual wall-clock/CPU cost should be measured on the
operator environment rather than inferred from one dataset alone.
