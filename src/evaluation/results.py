"""Verified saved-prediction evaluation; no waveform loading or training.

NPZ files use numeric/Unicode arrays only (allow_pickle=False). B's manifests
supply labels, masks and exact membership. Caller supplies run provenance; this
module can verify identity/coverage, not prove how a model was trained.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.data.splits import (label_columns, load_rotation,
                             mask_columns, rotation_filename, SPLITS_DIR)
from src.evaluation.contracts import validate_threshold_fit_split
from src.evaluation.metrics import compute_metrics, select_f1_thresholds, _inputs

# Counts only, matching E's public evaluation contract. No private lead masks.
LEAD_COUNTS = (12, 6, 4, 3, 2)
RESULT_COLUMNS = ('architecture', 'training_strategy', 'held_out_dataset',
                  'evaluation_split', 'lead_count', 'diagnosis', 'metric', 'value',
                  'seed', 'threshold_policy', 'threshold_source',
                  'checkpoint_sha256', 'config_sha256')
THRESHOLD_POLICIES = ('shared-12', 'per-lead')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def experiment_metadata(*, architecture, training_strategy, held_out_dataset,
                        seed, smoke, checkpoint, config):
    """Call after reloading the selected checkpoint; stores hashes and config text.

    Checkpoint content is never deserialized here. Do not pass credentials in config.
    """
    result = dict(architecture='rescnn' if architecture == 'residual_cnn' else architecture, training_strategy=training_strategy,
                  held_out_dataset=held_out_dataset, seed=seed, smoke=smoke,
                  checkpoint_sha256=sha256_file(checkpoint), config_sha256=sha256_file(config),
                  config_text=Path(config).read_bytes().decode('utf-8'))
    _check_experiment(result)
    return result


def _check_experiment(meta):
    if meta.get('architecture') not in ('rescnn', 'waveform_transformer', 'xgboost'):
        raise ValueError('architecture must be rescnn, waveform_transformer or xgboost')
    allowed = ('baseline',) if meta.get('architecture') == 'xgboost' else ('standard', 'structured_lead_dropout')
    if meta.get('training_strategy') not in allowed:
        raise ValueError('Invalid training_strategy')
    rotation_filename(meta.get('held_out_dataset'))
    if type(meta.get('seed')) is not int or type(meta.get('smoke')) is not bool:
        raise ValueError('seed must be int and smoke must be bool')
    for key in ('checkpoint_sha256', 'config_sha256'):
        value = meta.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError(f'{key} must be a SHA256 digest')
    text = meta.get('config_text')
    if not isinstance(text, str) or hashlib.sha256(text.encode()).hexdigest() != meta['config_sha256']:
        raise ValueError('config_text does not match config_sha256 (use UTF-8 config)')


def _strings(value, *, field, require_unique=False):
    values = np.asarray(value)
    if (values.ndim != 1 or not len(values)
            or not all(isinstance(item, (str, np.str_)) for item in values)):
        raise ValueError(f'{field} must be a nonempty string vector; missing IDs are invalid')
    values = values.astype(str)
    if any(not item or item != item.strip() for item in values):
        raise ValueError(f'{field} must contain nonempty, unpadded strings')
    if require_unique and len(set(values)) != len(values):
        raise ValueError(f'{field} must be unique within one prediction bundle')
    return values


def _keys(value):
    return _strings(value, field='record_key', require_unique=True)


def save_predictions(path, prediction, *, split, experiment):
    """Persist E's Trainer.predict dictionary, with explicit split/run provenance.

    Call once per split/lead, from the SAME reloaded checkpoint. Files cannot be
    overwritten. This is an F-owned adapter; E's Trainer is unchanged.
    """
    _check_experiment(experiment)
    if split not in ('val', 'test'):
        raise ValueError('Only val/test predictions may be saved for evaluation')
    lead = prediction.get('lead_count')
    if type(lead) is not int or lead not in LEAD_COUNTS:
        raise ValueError('Invalid lead_count')
    keys = _keys(prediction['record_key'])
    record_ids = _strings(prediction['record_id'], field='record_id')
    dataset_ids = _strings(prediction['dataset_id'], field='dataset_id')
    if len(record_ids) != len(keys) or len(dataset_ids) != len(keys):
        raise ValueError('record_id and dataset_id must have one entry per prediction')
    y, p, mask = _inputs(prediction['y_true'], prediction['y_prob'], prediction.get('label_mask'))
    labels = label_columns()
    if y.shape != (len(keys), len(labels)):
        raise ValueError('Prediction shape must match record keys and B label order')
    metadata = dict(version=1, split=split, lead_count=lead,
                    label_names=labels, experiment=experiment)
    path = Path(path)
    if path.suffix != '.npz':
        raise ValueError('Prediction filename must end in .npz')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.savez_compressed(stream, record_key=keys, record_id=record_ids,
                            dataset_id=dataset_ids, y_true=y, y_prob=p,
                            label_mask=mask.astype(np.uint8), metadata=json.dumps(metadata, allow_nan=False))


def load_predictions(path):
    """Read safe NPZ; alignment against authoritative manifests follows separately."""
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != {'record_key', 'record_id', 'dataset_id',
                               'y_true', 'y_prob', 'label_mask', 'metadata'}:
            raise ValueError('Unexpected prediction archive fields')
        meta = json.loads(str(saved['metadata'].item()))
        keys = _keys(saved['record_key'])
        record_ids = _strings(saved['record_id'], field='record_id')
        dataset_ids = _strings(saved['dataset_id'], field='dataset_id')
        if len(record_ids) != len(keys) or len(dataset_ids) != len(keys):
            raise ValueError('Prediction identity vectors must have matching lengths')
        y, p, mask = _inputs(saved['y_true'], saved['y_prob'], saved['label_mask'])
    if meta.get('version') != 1 or meta.get('split') not in ('val', 'test'):
        raise ValueError('Unsupported prediction metadata')
    if type(meta.get('lead_count')) is not int or meta['lead_count'] not in LEAD_COUNTS:
        raise ValueError('Invalid lead_count')
    _check_experiment(meta['experiment'])
    if meta.get('label_names') != label_columns() or y.shape != (len(keys), len(label_columns())):
        raise ValueError('Prediction labels/shape differ from frozen B label order')
    return dict(record_key=keys, record_id=record_ids, dataset_id=dataset_ids,
                y_true=y, y_prob=p, label_mask=mask, metadata=meta)


def _rotation(experiment):
    """Read B's unchanged frozen rotation and check isolation before scoring."""
    frame = load_rotation(experiment['held_out_dataset'], smoke=experiment['smoke'])
    names = label_columns()
    required = {'record_key', 'record_id', 'dataset', 'split', 'group_id', 'physical_sha256', *names}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError('Missing rotation columns/rows')
    _keys(frame.record_key.to_numpy())
    if set(frame.split) != {'train', 'val', 'test'}:
        raise ValueError('Rotation must contain train, val and test')
    held = frame.dataset == experiment['held_out_dataset']
    if not np.array_equal(held, frame.split == 'test'):
        raise ValueError('Held-out dataset must occur only and entirely in test')
    if not np.array_equal(frame.record_key, frame.dataset + '/' + frame.record_id):
        raise ValueError('Inconsistent manifest record identity')
    for column in ('group_id', 'physical_sha256'):
        known = frame[frame[column] != '']
        # group IDs are scoped by dataset; physical duplicate hashes are global.
        fields = ['dataset', column] if column == 'group_id' else [column]
        if (known.groupby(fields)['split'].nunique() > 1).any():
            raise ValueError(f'{column} crosses split boundaries')
    y = frame[names].to_numpy(dtype=float)
    masks = mask_columns()
    if masks and len(masks) != len(names):
        raise ValueError('Unsupported label-mask column count')
    m = frame[masks].to_numpy(dtype=float) if masks else np.ones_like(y)
    _inputs(y, np.zeros_like(y), m)
    return frame


def align_predictions(prediction, rotation):
    """Exact split coverage, then reorder scores to manifest order; reject bad truth."""
    split = prediction['metadata']['split']
    rows = rotation[rotation.split == split]
    keys = prediction['record_key']
    expected = rows.record_key.to_numpy()
    if set(keys) != set(expected):
        raise ValueError(f'{split}: record coverage mismatch (missing/extra IDs)')
    index = {key: i for i, key in enumerate(keys)}
    order = [index[key] for key in expected]
    y = rows[label_columns()].to_numpy(dtype=float)
    masks = mask_columns()
    mask = rows[masks].to_numpy(dtype=bool) if masks else np.ones_like(y, dtype=bool)
    expected_ids = rows.record_id.to_numpy(dtype=str)
    expected_datasets = rows.dataset.to_numpy(dtype=str)
    if not np.array_equal(prediction['record_id'][order], expected_ids):
        raise ValueError('Prediction record_id differs from authoritative manifest')
    if not np.array_equal(prediction['dataset_id'][order], expected_datasets):
        raise ValueError('Prediction dataset_id differs from authoritative manifest')
    if not np.array_equal(prediction['label_mask'][order], mask):
        raise ValueError('Prediction masks differ from authoritative manifest masks')
    if not np.array_equal(prediction['y_true'][order][mask], y[mask]):
        raise ValueError('Prediction labels differ from authoritative manifest labels')
    return dict(record_key=expected, record_id=expected_ids, dataset_id=expected_datasets,
                y_true=y, y_prob=prediction['y_prob'][order], label_mask=mask)


def _metric_rows(scores, experiment, lead, *, threshold_policy):
    rows = []
    for name, value in scores.items():
        if '/' in name:
            diagnosis, metric = name.split('/', 1)
        elif name.startswith('macro_'):
            diagnosis, metric = 'macro', name[6:]
        else:
            diagnosis, metric = 'macro', name
        rows.append(dict(architecture=experiment['architecture'],
                         training_strategy=experiment['training_strategy'],
                         held_out_dataset=experiment['held_out_dataset'],
                         evaluation_split='test', lead_count=lead,
                         diagnosis=diagnosis, metric=metric, value=value, seed=experiment['seed'],
                         threshold_policy=threshold_policy,
                         threshold_source='val' if metric == 'f1' else '',
                         checkpoint_sha256=experiment['checkpoint_sha256'],
                         config_sha256=experiment['config_sha256']))
    return rows


def evaluate_files(paths, output_dir, *, threshold_policy):
    """Validate ten saved files, fit validation cutoffs, write tables/provenance.

    threshold_policy is REQUIRED: shared-12 freezes 12-lead validation cutoffs
    across all test leads; per-lead fits each setting on matching validation.
    Team must agree on a policy before final experiments. No test cutoffs fitted.
    """
    if threshold_policy not in THRESHOLD_POLICIES:
        raise ValueError('Choose an explicit threshold policy')
    paths = list(map(Path, paths))
    if len(paths) != 10:
        raise ValueError('Require exactly ten files: val/test at all five leads')
    predictions = [load_predictions(p) for p in paths]
    experiment = predictions[0]['metadata']['experiment']
    table = {}
    for pred in predictions:
        meta = pred['metadata']
        if meta['experiment'] != experiment:
            raise ValueError('Mixed experiments/checkpoints/configs are forbidden')
        key = (meta['split'], meta['lead_count'])
        if key in table:
            raise ValueError('Duplicate split/lead predictions')
        table[key] = pred
    if set(table) != {(s, lead) for s in ('val', 'test') for lead in LEAD_COUNTS}:
        raise ValueError('Incomplete lead/split coverage')
    rotation = _rotation(experiment)
    aligned = {key: align_predictions(pred, rotation) for key, pred in table.items()}
    thresholds, rows, support, validation_support = {}, [], {}, {}
    for lead in LEAD_COUNTS:
        val = aligned['val', 12 if threshold_policy == 'shared-12' else lead]
        validate_threshold_fit_split(split='val')
        cutoffs = select_f1_thresholds(val['y_true'], val['y_prob'], val['label_mask'])
        thresholds[str(lead)] = cutoffs.tolist()
        validation_support[str(lead)] = []
        for j, name in enumerate(label_columns()):
            target = val['y_true'][val['label_mask'][:, j], j]
            positives = int(target.sum())
            validation_support[str(lead)].append(dict(
                label=name, n_observed=len(target), n_positive=positives,
                used_fallback=not (0 < positives < len(target))))
        test = aligned['test', lead]
        scores = compute_metrics(test['y_true'], test['y_prob'], test['label_mask'],
                                 thresholds=cutoffs, label_names=label_columns())
        rows.extend(_metric_rows(scores, experiment, lead, threshold_policy=threshold_policy))
        support[str(lead)] = {k: v for k, v in scores.items() if 'n_' in k or 'valid_classes' in k}
    from src.evaluation.robustness import delta_auroc
    rows.extend(delta_auroc(rows))
    manifest = SPLITS_DIR / rotation_filename(experiment['held_out_dataset'], experiment['smoke'])
    provenance = dict(version=1, experiment=experiment, label_names=label_columns(),
                      threshold_policy=threshold_policy, thresholds=thresholds,
                      threshold_source='development validation only',
                      auprc_convention='non-interpolated average precision',
                      delta_convention='AUROC(current leads) - AUROC(12 leads)',
                      manifest_sha256=sha256_file(manifest),
                      label_map_sha256=sha256_file(Path(__file__).resolve().parents[2] / 'manifests/labels/label_map.json'),
                      prediction_files=[dict(name=p.name, sha256=sha256_file(p)) for p in paths],
                      support=support, threshold_validation_support=validation_support, n_validation=int((rotation.split == 'val').sum()),
                      n_test=int((rotation.split == 'test').sum()))
    output = Path(output_dir)
    # Refuse overwrite so pilot/full or policy reruns cannot silently replace evidence.
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (output / 'evaluation.json').write_text(json.dumps(provenance, indent=2, allow_nan=False) + '\n')
    return rows
