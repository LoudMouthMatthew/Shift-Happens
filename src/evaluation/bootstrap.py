"""Paired bootstrap comparison of saved held-out prediction bundles.

Post-midterm Person B (bootstrap analysis). Analysis only: no training, no
threshold fitting, no change to results.csv or to the frozen evaluation policy.

Two bundles written by ``results.save_predictions`` are paired by stable record
identity (``record_key``) after both have been aligned to the frozen rotation
manifest, never by row position. Labels and masks come from the manifest.

Comparison kinds (roles are fixed by metadata; a wrong orientation raises):

``architecture``
    reference = ``rescnn``, candidate = ``waveform_transformer``; same
    training strategy, held-out dataset, seed, smoke flag and lead count.
``strategy``
    reference = ``standard``, candidate = ``structured_lead_dropout``; same
    architecture, held-out dataset, seed, smoke flag and lead count.
``lead``
    one experiment (identical checkpoint/config); reference = 12 leads,
    candidate = 6, 4, 3 or 2 leads.

``delta = candidate - reference``. For ``lead`` this is AUROC_L - AUROC_12,
the same sign as ``robustness.delta_auroc`` (negative = degradation).

Resampling is a cluster bootstrap over the manifest ``group_id`` of the
held-out test rows, so repeat PTB-XL patients and exact duplicate waveforms
move together. A record with an empty ``group_id`` is its own cluster. One
explicitly seeded PCG64 stream draws ``n_resample_units`` clusters with
replacement per replicate, sequentially, and both sides use the same index
vector. Intervals are percentiles of the replicate distribution.

The intervals describe held-out test-sample variability for FIXED trained
models only. They do not include training-seed variance, are not adjusted for
multiple comparisons, and are not causal evidence. See doc/bootstrap_analysis.md.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import sklearn

import src.evaluation.metrics as metrics_module
import src.evaluation.results as results_module
from src.data.labels import LABELS_DIR
from src.data.splits import SPLITS_DIR, label_columns, rotation_filename
from src.training.config import load_yaml
from src.evaluation.metrics import compute_metrics
from src.evaluation.results import _rotation, align_predictions, load_predictions, sha256_file

COMPARISON_KINDS = ('architecture', 'strategy', 'lead')
BOOTSTRAP_METRICS = ('auroc', 'auprc')  # threshold-free; F1 is deliberately excluded
RESAMPLE_UNIT = 'group'
CI_METHOD = 'percentile'
MIN_BOOTSTRAP = 100
MIN_VALID_REPLICATES = 2
REDUCED_LEADS = (6, 4, 3, 2)
ROOT = Path(__file__).resolve().parents[2]
ARCHITECTURE_CONFIG_PATHS = {
    'rescnn': ROOT / 'configs' / 'rescnn.yaml',
    'waveform_transformer': ROOT / 'configs' / 'transformer.yaml',
}
PRODUCTION_HPARAMS_PATH = ROOT / 'configs' / 'production_hparams.json'
BOOTSTRAP_COLUMNS = (
    'comparison_kind', 'held_out_dataset', 'evaluation_split', 'diagnosis', 'metric',
    'reference_architecture', 'reference_training_strategy', 'reference_lead_count',
    'reference_checkpoint_sha256',
    'candidate_architecture', 'candidate_training_strategy', 'candidate_lead_count',
    'candidate_checkpoint_sha256',
    'reference_value', 'candidate_value', 'delta',
    'reference_ci_low', 'reference_ci_high', 'candidate_ci_low', 'candidate_ci_high',
    'delta_ci_low', 'delta_ci_high', 'delta_se',
    'n_records', 'n_resample_units', 'n_bootstrap', 'n_valid_replicates',
    'ci_level', 'ci_method', 'resample_unit', 'bootstrap_seed', 'experiment_seed')
DELTA_CONVENTIONS = dict(
    architecture=('metric(waveform_transformer) - metric(rescnn); same training strategy, '
                  'held-out dataset, seed and lead count'),
    strategy=('metric(structured_lead_dropout) - metric(standard); same architecture, '
              'held-out dataset, seed and lead count'),
    lead='metric(L leads) - metric(12 leads); same checkpoint (sign as robustness.delta_auroc)')
INTERPRETATION = (
    'Percentile intervals from a paired cluster bootstrap over held-out test records. '
    'They quantify test-sample variability for fixed trained models only: they exclude '
    'training-seed variance, are not adjusted for multiple comparisons, and are not '
    'causal evidence.')


def _check_parameters(kind, seed, n_bootstrap, alpha):
    if kind not in COMPARISON_KINDS:
        raise ValueError(f'kind must be one of {COMPARISON_KINDS}')
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('seed must be an explicit non-negative integer')
    if (isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, (int, np.integer))
            or n_bootstrap < MIN_BOOTSTRAP):
        raise ValueError(f'n_bootstrap must be an integer >= {MIN_BOOTSTRAP}')
    if (isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating))
            or not 0 < alpha < 1):
        raise ValueError('alpha must be a number strictly between 0 and 1')


def _parsed_config_or_text(experiment):
    text = experiment["config_text"]
    try:
        config = json.loads(text)
    except json.JSONDecodeError:
        return text
    return config if isinstance(config, dict) else text


def _normalized_strategy_config(experiment):
    """Normalize only training_strategy; every other resolved setting must match."""
    config = _parsed_config_or_text(experiment)
    if not isinstance(config, dict):
        return config
    config["training_strategy"] = "__paired_strategy_comparison__"
    return config


def _normalized_architecture_config(experiment):
    """Normalize only expected architecture-specific fields for a fair contrast."""
    config = _parsed_config_or_text(experiment)
    if not isinstance(config, dict):
        return config
    config["architecture"] = "__paired_architecture_comparison__"
    config["model"] = "__architecture_specific_model__"
    training = config.get("training")
    if isinstance(training, dict):
        training["learning_rate"] = "__architecture_specific_frozen_lr__"
    return config



def _validate_frozen_architecture_run(experiment):
    architecture = experiment['architecture']
    config = _parsed_config_or_text(experiment)
    if not isinstance(config, dict):
        raise ValueError('architecture comparison requires JSON resolved run config')
    expected_architecture = 'residual_cnn' if architecture == 'rescnn' else 'waveform_transformer'
    if config.get('architecture') != expected_architecture:
        raise ValueError('architecture comparison run config has inconsistent architecture')
    expected_model = load_yaml(ARCHITECTURE_CONFIG_PATHS[architecture]).get('model')
    if config.get('model') != expected_model:
        raise ValueError(f'{architecture} model config differs from the frozen architecture config')
    hparams = json.loads(PRODUCTION_HPARAMS_PATH.read_text())
    if hparams.get('version') != 1 or hparams.get('status') != 'frozen':
        raise RuntimeError('Frozen production hyperparameter file is invalid')
    expected_lr = float(hparams['learning_rates'][expected_architecture][experiment['held_out_dataset']])
    training = config.get('training')
    try:
        actual_lr = float(training['learning_rate'])
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError('architecture comparison run config is missing training.learning_rate') from exc
    if not np.isfinite(actual_lr) or actual_lr != expected_lr:
        raise ValueError(
            f'{architecture} learning rate {actual_lr} differs from frozen value {expected_lr}'
        )


def _check_roles(kind, reference, candidate):
    ref, cand = reference['metadata'], candidate['metadata']
    for role, meta in (('reference', ref), ('candidate', cand)):
        if meta['split'] != 'test':
            raise ValueError(f'{role} must be a held-out test bundle; validation bundles are not compared')
    a, b = ref['experiment'], cand['experiment']
    if kind == 'architecture':
        _validate_frozen_architecture_run(a)
        _validate_frozen_architecture_run(b)
        for key in ('training_strategy', 'held_out_dataset', 'seed', 'smoke'):
            if a[key] != b[key]:
                raise ValueError(f'architecture comparison requires matching {key}')
        if (a['architecture'], b['architecture']) != ('rescnn', 'waveform_transformer'):
            raise ValueError('architecture comparison requires reference=rescnn and candidate=waveform_transformer')
        if ref['lead_count'] != cand['lead_count']:
            raise ValueError('architecture comparison requires matching lead_count')
        if _normalized_architecture_config(a) != _normalized_architecture_config(b):
            raise ValueError('architecture comparison requires matching shared run config')
        if a['checkpoint_sha256'] == b['checkpoint_sha256']:
            raise ValueError('architecture comparison cannot share a checkpoint')
    elif kind == 'strategy':
        for key in ('architecture', 'held_out_dataset', 'seed', 'smoke'):
            if a[key] != b[key]:
                raise ValueError(f'strategy comparison requires matching {key}')
        if a['architecture'] == 'xgboost':
            raise ValueError('XGBoost has no training-strategy contrast')
        if (a['training_strategy'], b['training_strategy']) != ('standard', 'structured_lead_dropout'):
            raise ValueError('strategy comparison requires reference=standard and '
                             'candidate=structured_lead_dropout')
        if ref['lead_count'] != cand['lead_count']:
            raise ValueError('strategy comparison requires matching lead_count')
        if _normalized_strategy_config(a) != _normalized_strategy_config(b):
            raise ValueError('strategy comparison requires matching run config except training_strategy')
        if a['checkpoint_sha256'] == b['checkpoint_sha256']:
            raise ValueError('standard and structured bundles cannot share a checkpoint')
    else:
        if a != b:
            raise ValueError('lead comparison requires one experiment (identical checkpoint, config, seed)')
        if ref['lead_count'] != 12 or cand['lead_count'] not in REDUCED_LEADS:
            raise ValueError('lead comparison requires reference=12 leads and candidate in 6/4/3/2')


def _paired_arrays(reference, candidate):
    """Align both bundles to the manifest's test rows; pair by record_key only."""
    rotation = _rotation(reference['metadata']['experiment'])
    ref = align_predictions(reference, rotation)
    cand = align_predictions(candidate, rotation)
    if not np.array_equal(ref['record_key'], cand['record_key']):
        raise ValueError('Bundles do not cover the same record identities')
    if not (np.array_equal(ref['label_mask'], cand['label_mask'])
            and np.array_equal(ref['y_true'][ref['label_mask']], cand['y_true'][cand['label_mask']])):
        raise ValueError('Bundles disagree on labels or label masks')
    rows = rotation[rotation.split == 'test']
    if not np.array_equal(rows.record_key.to_numpy(dtype=str), ref['record_key']):
        raise ValueError('Aligned records differ from manifest test order')
    return ref, cand, rows.group_id.to_numpy(dtype=str)


def resample_units(record_keys, group_ids):
    """Return (order, starts, sizes) describing clusters in first-appearance order.

    ``order[starts[u]:starts[u] + sizes[u]]`` are the record indices of cluster
    ``u``. A record whose group_id is empty forms its own cluster. When every
    cluster is a singleton, cluster ``u`` is record ``u``.
    """
    keys = np.asarray(record_keys, dtype=str)
    groups = np.asarray(group_ids, dtype=str)
    if keys.ndim != 1 or keys.shape != groups.shape or not len(keys):
        raise ValueError('record_keys and group_ids must be matching nonempty vectors')
    labels = np.array([f'group:{g}' if g else f'record:{k}' for k, g in zip(keys, groups)])
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first, kind='stable')] = np.arange(len(first))
    unit = rank[inverse.reshape(-1)]
    order = np.argsort(unit, kind='stable')
    sizes = np.bincount(unit, minlength=len(first))
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    return order, starts, sizes


def draw_indices(rng, order, starts, sizes):
    """One replicate: draw len(sizes) clusters with replacement, return record indices."""
    draws = rng.integers(0, len(sizes), size=len(sizes))
    counts = sizes[draws]
    ends = np.cumsum(counts)
    offsets = (np.arange(ends[-1]) - np.repeat(ends - counts, counts)
               + np.repeat(starts[draws], counts))
    return order[offsets]


def _scopes(names):
    return [(diagnosis, metric) for metric in BOOTSTRAP_METRICS for diagnosis in (*names, 'macro')]


def _scores(y, p, mask, names):
    """Scope vector; macro counts only when all K labels are defined (no denominator drift)."""
    result = compute_metrics(y, p, mask, label_names=names)
    values = []
    for diagnosis, metric in _scopes(names):
        if diagnosis != 'macro':
            values.append(result[f'{diagnosis}/{metric}'])
        elif result[f'{metric}_valid_classes'] == len(names):
            values.append(result[f'macro_{metric}'])
        else:
            values.append(float('nan'))
    return np.asarray(values, dtype=np.float64)


def bootstrap_arrays(y, mask, p_reference, p_candidate, record_keys, group_ids, *,
                     seed, n_bootstrap, alpha, allow_degenerate=False, label_names=None):
    """Paired cluster bootstrap on already-aligned arrays; returns one stats dict per scope."""
    names = label_columns() if label_names is None else list(label_names)
    q = (alpha / 2, 1 - alpha / 2)
    point_ref, point_cand = _scores(y, p_reference, mask, names), _scores(y, p_candidate, mask, names)
    scopes = _scopes(names)
    for j, scope in enumerate(scopes):
        if not (np.isfinite(point_ref[j]) and np.isfinite(point_cand[j])):
            raise ValueError(f'{scope} is undefined on the full held-out set; cannot bootstrap it')
    order, starts, sizes = resample_units(record_keys, group_ids)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    ref_reps = np.empty((n_bootstrap, len(scopes)))
    cand_reps = np.empty((n_bootstrap, len(scopes)))
    for b in range(n_bootstrap):
        idx = draw_indices(rng, order, starts, sizes)
        ref_reps[b] = _scores(y[idx], p_reference[idx], mask[idx], names)
        cand_reps[b] = _scores(y[idx], p_candidate[idx], mask[idx], names)
    valid = np.isfinite(ref_reps) & np.isfinite(cand_reps)
    stats = []
    for j, (diagnosis, metric) in enumerate(scopes):
        n_valid = int(valid[:, j].sum())
        if n_valid < n_bootstrap and not allow_degenerate:
            raise ValueError(f'{n_bootstrap - n_valid} of {n_bootstrap} bootstrap replicates are '
                             f'undefined for {diagnosis}/{metric}; pass allow_degenerate=True to drop them')
        if n_valid < MIN_VALID_REPLICATES:
            raise ValueError(f'Fewer than {MIN_VALID_REPLICATES} valid replicates for {diagnosis}/{metric}')
        r, c = ref_reps[valid[:, j], j], cand_reps[valid[:, j], j]
        d = c - r
        ci = {name: [float(v) for v in np.quantile(values, q, method='linear')]
              for name, values in (('reference', r), ('candidate', c), ('delta', d))}
        stats.append(dict(
            diagnosis=diagnosis, metric=metric,
            reference_value=float(point_ref[j]), candidate_value=float(point_cand[j]),
            delta=float(point_cand[j] - point_ref[j]),
            reference_ci_low=ci['reference'][0], reference_ci_high=ci['reference'][1],
            candidate_ci_low=ci['candidate'][0], candidate_ci_high=ci['candidate'][1],
            delta_ci_low=ci['delta'][0], delta_ci_high=ci['delta'][1],
            delta_se=float(np.std(d, ddof=1)), n_valid_replicates=n_valid))
    return dict(stats=stats, n_records=int(len(order)), n_resample_units=int(len(sizes)))


def paired_bootstrap(reference_path, candidate_path, *, kind, seed, n_bootstrap=2000,
                     alpha=0.05, allow_degenerate=False):
    """Compare two saved held-out test bundles; returns {'rows', 'provenance'} (nothing written)."""
    _check_parameters(kind, seed, n_bootstrap, alpha)
    paths = Path(reference_path), Path(candidate_path)
    reference, candidate = (load_predictions(p) for p in paths)
    _check_roles(kind, reference, candidate)
    ref, cand, groups = _paired_arrays(reference, candidate)
    names = label_columns()
    boot = bootstrap_arrays(ref['y_true'], ref['label_mask'], ref['y_prob'], cand['y_prob'],
                            ref['record_key'], groups, seed=seed, n_bootstrap=n_bootstrap,
                            alpha=alpha, allow_degenerate=allow_degenerate, label_names=names)
    ref_meta, cand_meta = reference['metadata'], candidate['metadata']
    a, b = ref_meta['experiment'], cand_meta['experiment']
    shared = dict(comparison_kind=kind, held_out_dataset=a['held_out_dataset'], evaluation_split='test',
                  reference_architecture=a['architecture'],
                  reference_training_strategy=a['training_strategy'],
                  reference_lead_count=ref_meta['lead_count'],
                  reference_checkpoint_sha256=a['checkpoint_sha256'],
                  candidate_architecture=b['architecture'],
                  candidate_training_strategy=b['training_strategy'],
                  candidate_lead_count=cand_meta['lead_count'],
                  candidate_checkpoint_sha256=b['checkpoint_sha256'],
                  n_records=boot['n_records'], n_resample_units=boot['n_resample_units'],
                  n_bootstrap=int(n_bootstrap), ci_level=1 - alpha, ci_method=CI_METHOD,
                  resample_unit=RESAMPLE_UNIT, bootstrap_seed=int(seed), experiment_seed=a['seed'])
    rows = [{column: dict(shared, **stat)[column] for column in BOOTSTRAP_COLUMNS}
            for stat in boot['stats']]
    manifest = SPLITS_DIR / rotation_filename(a['held_out_dataset'], a['smoke'])
    provenance = dict(
        version=1, comparison_kind=kind, delta_convention=DELTA_CONVENTIONS[kind],
        evaluation_split='test', held_out_dataset=a['held_out_dataset'], smoke=a['smoke'],
        label_names=names, metrics=list(BOOTSTRAP_METRICS),
        inputs=[dict(role=role, name=path.name, sha256=sha256_file(path),
                     lead_count=meta['lead_count'], experiment=meta['experiment'])
                for role, path, meta in (('reference', paths[0], ref_meta),
                                         ('candidate', paths[1], cand_meta))],
        manifest_sha256=sha256_file(manifest),
        label_map_sha256=sha256_file(LABELS_DIR / 'label_map.json'),
        implementation_sha256={
            'src/evaluation/bootstrap.py': sha256_file(Path(__file__).resolve()),
            'src/evaluation/metrics.py': sha256_file(Path(metrics_module.__file__).resolve()),
            'src/evaluation/results.py': sha256_file(Path(results_module.__file__).resolve()),
        },
        frozen_config_sha256={
            'configs/rescnn.yaml': sha256_file(ARCHITECTURE_CONFIG_PATHS['rescnn']),
            'configs/transformer.yaml': sha256_file(ARCHITECTURE_CONFIG_PATHS['waveform_transformer']),
            'configs/production_hparams.json': sha256_file(PRODUCTION_HPARAMS_PATH),
        },
        resample_unit=RESAMPLE_UNIT,
        resample_unit_definition='manifest group_id of held-out test rows; empty group_id = own record',
        n_records=boot['n_records'], n_resample_units=boot['n_resample_units'],
        n_bootstrap=int(n_bootstrap), bootstrap_seed=int(seed),
        rng='numpy.random.PCG64; one sequential draw of n_resample_units clusters per replicate',
        alpha=float(alpha), ci_level=1 - alpha,
        ci_method=f'{CI_METHOD} (numpy.quantile, method=linear)',
        allow_degenerate=bool(allow_degenerate),
        macro_validity='macro counts only replicates where all K labels are defined',
        software=dict(numpy=np.__version__, scikit_learn=sklearn.__version__),
        interpretation=INTERPRETATION)
    return dict(rows=rows, provenance=provenance)


def write_bootstrap(result, output_dir):
    """Write bootstrap.csv and bootstrap.json to a NEW directory; refuses to overwrite."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'bootstrap.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=BOOTSTRAP_COLUMNS)
        writer.writeheader()
        writer.writerows(result['rows'])
    (output / 'bootstrap.json').write_text(
        json.dumps(result['provenance'], indent=2, allow_nan=False) + '\n')
    return result['rows']
