"""Person F baseline: fixed features, independent binary XGBoosts, frozen splits.

No hyperparameter search, early stopping, resplitting or test-based tuning.
Imports torch/WFDB/XGBoost lazily so pure feature/cache tests run without them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.baselines import baseline_progress as run_progress
from src.baselines.extraction_progress import (extraction_lock, json_digest, publish_file,
                                              quarantine_uncommitted, recovery_inventory,
                                              sync_directory, write_json_atomic)
from src.baselines.features import FEATURE_VERSION, extract_features, feature_names
from src.data.splits import (SPLITS_DIR, label_columns, mask_columns, rotation_filename)
from src.evaluation.metrics import _inputs
from src.evaluation.results import (_keys, _strings, _rotation, align_predictions, evaluate_files,
                                    experiment_metadata, save_predictions, sha256_file, LEAD_COUNTS)
from src.evaluation.results import load_predictions

ROOT = Path(__file__).resolve().parents[2]
# Four float32 epsilon units in absolute probability, with no relative tolerance.
RELOAD_ATOL = float(4 * np.finfo(np.float32).eps)
PARAMETERS = dict(n_estimators=100, max_depth=3, learning_rate=.05,
                  min_child_weight=1, subsample=1., colsample_bytree=1.,
                  reg_lambda=1., reg_alpha=0., objective='binary:logistic',
                  eval_metric='logloss', tree_method='hist', n_jobs=1)


def _xgb_classifier():
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError('XGBoost is required for fitting/reloading: python -m pip install "xgboost>=1.7"') from exc
    return XGBClassifier


def _x(value):
    value = np.asarray(value, dtype=np.float32)
    if value.ndim != 2 or not len(value) or value.shape[1] != len(feature_names()) or not np.isfinite(value).all():
        raise ValueError('Features must be finite nonempty [N,120]')
    return value


def check_reload_predictions(before, after):
    """Accept bounded float32 prediction roundoff, reject nonfinite/large changes.

    The bound is 4*float32 epsilon (~4.77e-7) in absolute probability. It is
    independent of test performance. Return measured maximum absolute error.
    """
    before, after = np.asarray(before, dtype=np.float64), np.asarray(after, dtype=np.float64)
    _inputs(np.zeros_like(before), before, None)
    _inputs(np.zeros_like(after), after, None)
    if before.shape != after.shape:
        raise ValueError('Reloaded prediction shape differs')
    np.testing.assert_allclose(before, after, rtol=0, atol=RELOAD_ATOL)
    return float(np.max(np.abs(before-after)))


class XGBoostBaseline:
    """One observed-training-label model per diagnosis; single-class fallback logged."""
    def __init__(self, *, seed=42):
        if type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError('seed must be an integer in [0,2**31)')
        self.seed = seed
        self.models = []
        self.support = []

    def fit(self, x_train, y_train, label_mask=None):
        x = _x(x_train)
        y, _, mask = _inputs(y_train, np.zeros_like(y_train, dtype=float), label_mask)
        if y.shape != (len(x), len(label_columns())):
            raise ValueError('Training labels must match [N,K] in frozen label order')
        self.models, self.support = [], []
        for j, name in enumerate(label_columns()):
            observed = mask[:, j]
            target = y[observed, j]
            if not len(target):
                raise ValueError(f'No observed training labels for {name}')
            positive = int(target.sum())
            if positive in (0, len(target)):
                model = float(target[0])
            else:
                model = _xgb_classifier()(**PARAMETERS, random_state=self.seed)
                model.fit(x[observed], target.astype(np.int32))
            self.models.append(model)
            self.support.append(dict(label=name, n_observed=len(target), n_positive=positive,
                                     constant_probability=model if isinstance(model, float) else None))
        return self

    def predict_proba(self, features):
        x = _x(features)
        if len(self.models) != len(label_columns()):
            raise ValueError('Model is not fitted for all frozen diagnoses')
        scores = np.column_stack([np.full(len(x), model) if isinstance(model, float)
                                  else model.predict_proba(x)[:, 1] for model in self.models])
        _inputs(np.zeros_like(scores), scores, None)
        return scores

    def save(self, directory):
        """Native XGBoost JSON files plus hash-linked bundle metadata; no pickle."""
        if len(self.models) != len(label_columns()):
            raise ValueError('Model is not fitted')
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        entries = []
        for j, model in enumerate(self.models):
            if isinstance(model, float):
                entries.append(dict(constant=model))
            else:
                name = f'label_{j}.json'
                model.save_model(str(directory/name))
                entries.append(dict(file=name, sha256=sha256_file(directory/name)))
        import importlib.metadata
        try:
            version = importlib.metadata.version('xgboost')
        except importlib.metadata.PackageNotFoundError:
            version = None  # A fully single-class fallback does not import XGBoost.
        bundle = dict(version=1, seed=self.seed, label_names=label_columns(),
                      feature_version=FEATURE_VERSION, feature_code_sha256=sha256_file(ROOT/'src/baselines/features.py'),
                      feature_names=feature_names(), parameters=PARAMETERS,
                      xgboost_version=version, support=self.support, models=entries)
        path = directory/'bundle.json'
        path.write_text(json.dumps(bundle, indent=2, allow_nan=False)+'\n')
        return path

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        info = json.loads((directory/'bundle.json').read_text())
        if (info.get('version') != 1 or info.get('feature_version') != FEATURE_VERSION
                or info.get('feature_code_sha256') != sha256_file(ROOT/'src/baselines/features.py')
                or info.get('feature_names') != feature_names()
                or info.get('parameters') != PARAMETERS
                or info.get('label_names') != label_columns() or len(info.get('models', [])) != len(label_columns())):
            raise ValueError('Baseline bundle schema/features/labels mismatch')
        result = cls(seed=info['seed'])
        for j, entry in enumerate(info['models']):
            if 'constant' in entry:
                if type(entry['constant']) not in (int, float) or entry['constant'] not in (0., 1.):
                    raise ValueError('Invalid single-class fallback')
                model = float(entry['constant'])
            else:
                if entry['file'] != f'label_{j}.json':
                    raise ValueError('Unexpected model filename')
                path = directory/entry['file']
                if sha256_file(path) != entry['sha256']:
                    raise ValueError('Saved XGBoost model hash mismatch')
                model = _xgb_classifier()(n_jobs=1)
                model.load_model(str(path))
                model.set_params(n_jobs=1)
            result.models.append(model)
        result.support = info['support']
        return result


def cache_metadata(held_out_dataset, smoke):
    """Feature cache is bound to B's artifacts, A's code/config and this recipe."""
    return dict(version=1, feature_version=FEATURE_VERSION, feature_names=feature_names(),
                held_out_dataset=held_out_dataset, smoke=smoke,
                manifest_sha256=sha256_file(SPLITS_DIR/rotation_filename(held_out_dataset, smoke)),
                label_map_sha256=sha256_file(ROOT/'manifests/labels/label_map.json'),
                data_config_sha256=sha256_file(ROOT/'configs/data.json'),
                preprocessing_sha256=sha256_file(ROOT/'src/data/preprocessing.py'),
                loader_sha256=sha256_file(ROOT/'src/data/loader.py'),
                lead_masks_sha256=sha256_file(ROOT/'src/masking/lead_masks.py'),
                feature_code_sha256=sha256_file(ROOT/'src/baselines/features.py'))


def _save_features(path, features, rows, metadata):
    x = _x(features)
    keys = _keys(rows.record_key.to_numpy())
    names, masks = label_columns(), mask_columns()
    y = rows[names].to_numpy(dtype=float)
    m = rows[masks].to_numpy(dtype=float) if masks else np.ones_like(y)
    _inputs(y, np.zeros_like(y), m)
    if len(x) != len(rows):
        raise ValueError('Feature/manifest row count mismatch')
    with Path(path).open('xb') as stream:
        np.savez_compressed(stream, features=x, record_key=keys,
                            record_id=rows.record_id.to_numpy(dtype=str),
                            dataset_id=rows.dataset.to_numpy(dtype=str),
                            y_true=y, label_mask=m,
                            metadata=json.dumps(metadata, allow_nan=False))


def read_features(path, rotation, expected_metadata, *, split, lead_count):
    """Exact coverage and authoritative labels/masks; reorder cached features by ID."""
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != {'features', 'record_key', 'record_id', 'dataset_id',
                               'y_true', 'label_mask', 'metadata'}:
            raise ValueError('Unexpected feature archive fields')
        meta = json.loads(str(saved['metadata'].item()))
        if meta != dict(expected_metadata, split=split, lead_count=lead_count):
            raise ValueError('Stale/wrong feature cache provenance, split or lead count')
        x = _x(saved['features'])
        keys = _keys(saved['record_key'])
        record_ids = _strings(saved['record_id'], field='record_id')
        dataset_ids = _strings(saved['dataset_id'], field='dataset_id')
        if len(record_ids) != len(keys) or len(dataset_ids) != len(keys):
            raise ValueError('Feature identity vectors must have matching lengths')
        y, _, mask = _inputs(saved['y_true'], np.zeros_like(saved['y_true']), saved['label_mask'])
    if y.shape != (len(keys), len(label_columns())) or len(x) != len(keys):
        raise ValueError('Invalid feature archive dimensions')
    pred = dict(record_key=keys, record_id=record_ids, dataset_id=dataset_ids,
                y_true=y, label_mask=mask, y_prob=np.zeros_like(y), metadata=dict(split=split))
    aligned = align_predictions(pred, rotation)
    index = {key: i for i, key in enumerate(keys)}
    order = [index[key] for key in aligned['record_key']]
    return x[order], aligned


def _chunk_metadata(provenance, unit):
    return dict(version=1, provenance_sha256=json_digest(provenance),
                split=unit['split'], start=unit['start'], stop=unit['stop'],
                lead_counts=list(LEAD_COUNTS))


def _chunk_arrays(features, rows, metadata):
    names, masks = label_columns(), mask_columns()
    y = rows[names].to_numpy(dtype=float)
    m = rows[masks].to_numpy(dtype=float) if masks else np.ones_like(y)
    _inputs(y, np.zeros_like(y), m)
    arrays = dict(record_key=_keys(rows.record_key.to_numpy()),
                  record_id=rows.record_id.to_numpy(dtype=str),
                  dataset_id=rows.dataset.to_numpy(dtype=str),
                  physical_sha256=rows.physical_sha256.to_numpy(dtype=str),
                  y_true=y, label_mask=m,
                  metadata=np.asarray(json.dumps(metadata, allow_nan=False)))
    for lead in LEAD_COUNTS:
        x = _x(features[lead])
        if len(x) != len(rows):
            raise ValueError('Chunk feature/manifest row count mismatch')
        arrays[f'features_{lead}'] = x
    return arrays


def _read_chunk(path, rows, metadata, expected_sha256=None):
    """Verify every lead and ordered manifest identity before using a chunk."""
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise ValueError('Committed extraction chunk hash mismatch')
    names, masks = label_columns(), mask_columns()
    expected_y = rows[names].to_numpy(dtype=float)
    expected_m = rows[masks].to_numpy(dtype=float) if masks else np.ones_like(expected_y)
    identity = dict(record_key=rows.record_key.to_numpy(dtype=str),
                    record_id=rows.record_id.to_numpy(dtype=str),
                    dataset_id=rows.dataset.to_numpy(dtype=str),
                    physical_sha256=rows.physical_sha256.to_numpy(dtype=str))
    required = {*identity, 'y_true', 'label_mask', 'metadata',
                *(f'features_{lead}' for lead in LEAD_COUNTS)}
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != required or json.loads(str(saved['metadata'].item())) != metadata:
            raise ValueError('Extraction chunk schema/provenance mismatch')
        _keys(saved['record_key'])
        for name, expected in identity.items():
            if not np.array_equal(saved[name], expected):
                raise ValueError(f'Extraction chunk {name} differs from ordered manifest')
        y, _, m = _inputs(saved['y_true'], np.zeros_like(saved['y_true']), saved['label_mask'])
        if (not np.array_equal(y, expected_y, equal_nan=True)
                or not np.array_equal(m, expected_m)):
            raise ValueError('Extraction chunk labels/masks differ from manifest')
        result = {}
        for lead in LEAD_COUNTS:
            raw = saved[f'features_{lead}']
            x = _x(raw)
            if raw.dtype != np.dtype('float32') or len(x) != len(rows):
                raise ValueError('Extraction chunk must contain float32 [N,120] per lead')
            result[lead] = x
    return result


def _extraction_provenance(rotation, metadata, config, chunk_size):
    from importlib.metadata import version
    return dict(cache_metadata=metadata, effective_data_config=config,
                label_names=label_columns(), mask_columns=mask_columns(),
                lead_counts=list(LEAD_COUNTS), chunk_size=chunk_size,
                # Split file hash pins all fields; this also makes ordering explicit.
                ordered_records_sha256=json_digest(json.loads(rotation[
                    ['split', 'record_key', 'record_id', 'dataset', 'physical_sha256',
                     *label_columns(), *mask_columns()]].to_json(orient='records'))),
                extraction_code_sha256=sha256_file(Path(__file__)),
                persistence_code_sha256=sha256_file(ROOT/'src/baselines/extraction_progress.py'),
                dependency_versions={name: version(name) for name in
                                     ('numpy', 'scipy', 'pandas', 'torch', 'wfdb')})


def _verify_complete_extraction(cache, metadata):
    """New caches require committed hashes; legacy complete caches remain readable."""
    progress = cache/'progress.json'
    if progress.is_symlink():
        raise ValueError('Extraction progress state must not be a symlink')
    if not progress.exists():
        if any((cache/name).exists() for name in ('chunks', '.staging', '.extraction.lock')):
            raise ValueError('Extraction progress state is missing')
        return
    state = json.loads(progress.read_text())
    if (not isinstance(state, dict) or type(state.get('version')) is not int
            or state['version'] != 1 or state.get('workflow') != 'xgboost-extraction'
            or state.get('stage') != 'complete'
            or not isinstance(state.get('provenance'), dict)
            or state['provenance'].get('cache_metadata') != metadata):
        raise ValueError('Extraction progress is incomplete or incompatible')
    required = {f'{split}_{lead}.npz' for split in ('train', 'val', 'test') for lead in LEAD_COUNTS}
    required.add('cache.json')
    artifacts = state.get('artifacts', {})
    if not isinstance(artifacts, dict) or set(artifacts) != required:
        raise ValueError('Extraction progress lacks required final artifacts')
    for name in sorted(required):
        if ((cache/name).is_symlink() or not (cache/name).is_file()
                or sha256_file(cache/name) != artifacts[name]):
            raise ValueError(f'Committed extraction artifact missing or hash mismatch: {name}')


def _extraction_plan(rotation, chunk_size):
    plan = []
    for split in ('train', 'val', 'test'):
        count = int((rotation.split == split).sum())
        plan.extend(dict(split=split, start=start, stop=min(start+chunk_size, count),
                         path=f'chunks/{split}_{start:08d}.npz')
                    for start in range(0, count, chunk_size))
    return plan


def _final_cache_names():
    return [f'{split}_{lead}.npz' for split in ('train', 'val', 'test') for lead in LEAD_COUNTS] + ['cache.json']


def _load_extraction_state(directory, provenance, plan, rotation, metadata):
    """Validate all committed work and the entire active layout before mutation."""
    path = directory/'progress.json'
    if path.is_symlink() or not path.is_file():
        raise ValueError('Missing or invalid extraction progress state')

    def unique_object(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f'Duplicate extraction state key: {key}')
            value[key] = item
        return value

    try:
        state = json.loads(path.read_text(), object_pairs_hook=unique_object)
        # Also reject non-standard JSON constants such as NaN/Infinity.
        json_digest(state)
    except (OSError, ValueError) as exc:
        raise ValueError('Malformed extraction progress state') from exc
    required = {'version', 'workflow', 'stage', 'provenance', 'plan', 'chunks', 'artifacts'}
    if (not isinstance(state, dict) or set(state) != required
            or type(state['version']) is not int or state['version'] != 1
            or state['workflow'] != 'xgboost-extraction'
            or state['stage'] not in ('extracting', 'assembling', 'complete')):
        raise ValueError('Unsupported extraction progress schema/stage')
    if json_digest(state['provenance']) != json_digest(provenance):
        raise ValueError('Extraction resume provenance mismatch; use the original inputs/code/settings or a fresh directory')
    if json_digest(state['plan']) != json_digest(plan):
        raise ValueError('Extraction chunk plan differs from authoritative rotation')
    chunks, artifacts = state['chunks'], state['artifacts']
    if not isinstance(chunks, list) or len(chunks) > len(plan) or not isinstance(artifacts, dict):
        raise ValueError('Invalid extraction committed-work state')

    def digest_ok(value):
        return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)

    for expected, unit in zip(plan, chunks):
        if (not isinstance(unit, dict) or set(unit) != {*expected, 'sha256'}
                or json_digest({key: unit[key] for key in expected}) != json_digest(expected)
                or not digest_ok(unit['sha256'])):
            raise ValueError('Committed extraction chunks must be an exact ordered plan prefix; no gaps or duplicates')
    final_names = _final_cache_names()
    if (len(artifacts) > len(final_names) or set(artifacts) != set(final_names[:len(artifacts)])
            or not all(digest_ok(value) for value in artifacts.values())):
        raise ValueError('Invalid extraction final-artifact coverage/hashes')
    if ((state['stage'] == 'extracting' and artifacts)
            or (state['stage'] != 'extracting' and len(chunks) != len(plan))
            or (state['stage'] == 'complete' and len(artifacts) != len(final_names))):
        raise ValueError('Extraction stage and committed coverage disagree')
    candidates = recovery_inventory(directory,
                                    planned_chunks={unit['path'] for unit in plan},
                                    committed_chunks={unit['path'] for unit in chunks},
                                    planned_artifacts=set(final_names),
                                    committed_artifacts=set(artifacts))
    for unit in chunks:
        chunk = directory/unit['path']
        if not chunk.is_file():
            raise ValueError(f"Committed extraction chunk is missing: {unit['path']}")
        rows = rotation[rotation.split == unit['split']].iloc[unit['start']:unit['stop']]
        _read_chunk(chunk, rows, _chunk_metadata(provenance, unit), unit['sha256'])
    for name, digest in artifacts.items():
        artifact = directory/name
        if not artifact.is_file() or sha256_file(artifact) != digest:
            raise ValueError(f'Committed extraction artifact missing or hash mismatch: {name}')
        if name == 'cache.json':
            if json.loads(artifact.read_text()) != metadata:
                raise ValueError('Committed cache metadata is incompatible')
        else:
            split, lead = name.removesuffix('.npz').split('_')
            read_features(artifact, rotation, metadata, split=split, lead_count=int(lead))
    return state, candidates


def extract_cache(*, held_out_dataset, smoke, data_root, output_dir, chunk_size=256, resume=False):
    """Load each raw record ONCE using A; cache all five fixed lead conditions.

    Every manifest row must succeed. Errors abort; records are never skipped.
    Train/val/test each contain 12/6/4/3/2-lead feature caches so the final
    proposal-matched baseline can fit one independent model per lead condition.
    A's audited raw waveform hash verification remains enabled. Commit verified
    chunks incrementally, then assemble the same 15 public archives. A failure
    retains committed chunks plus INCOMPLETE. Explicit resume validates all state
    before quarantining uncommitted work and continuing from the committed prefix.
    """
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError('chunk_size must be a positive integer')
    if type(resume) is not bool:
        raise ValueError('resume must be bool')
    from src.data.preprocessing import load_config
    from src.masking.lead_masks import DEFAULT_LEAD_CONFIGURATIONS
    if tuple(DEFAULT_LEAD_CONFIGURATIONS) != LEAD_COUNTS:
        raise ValueError('E evaluation lead contract changed')
    rotation = _rotation(dict(held_out_dataset=held_out_dataset, smoke=smoke))
    config = load_config()
    metadata = cache_metadata(held_out_dataset, smoke)
    provenance = _extraction_provenance(rotation, metadata, config, chunk_size)
    plan = _extraction_plan(rotation, chunk_size)
    directory = Path(output_dir)
    if resume:
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError('Resume requires an existing extraction directory, not a symlink')
    else:
        directory.mkdir(parents=True, exist_ok=False)
        sync_directory(directory.parent)
    with extraction_lock(directory, create=not resume):
        if resume:
            state, candidates = _load_extraction_state(directory, provenance, plan, rotation, metadata)
            # Only recognized uncommitted files may move, after ALL validation.
            if state['stage'] != 'complete' and not (directory/'INCOMPLETE').exists():
                write_json_atomic(directory/'INCOMPLETE', dict(message='Extraction incomplete; do not use this directory.'))
            quarantine_uncommitted(directory, candidates)
            if state['stage'] == 'complete':
                if (directory/'INCOMPLETE').exists():
                    (directory/'INCOMPLETE').unlink()
                    sync_directory(directory)
                print('Extraction already complete; verified saved chunks and final caches.', flush=True)
                return directory
        else:
            write_json_atomic(directory/'INCOMPLETE', dict(message='Extraction incomplete; do not use this directory.'))
            state = dict(version=1, workflow='xgboost-extraction', stage='extracting',
                         provenance=provenance, plan=plan, chunks=[], artifacts={})
            write_json_atomic(directory/'progress.json', state)
        return _continue_extraction(directory, state, rotation, metadata, config, data_root)


def _continue_extraction(directory, state, rotation, metadata, config, data_root):
    from src.data.loader import ECGDataset
    from src.masking.lead_masks import apply_lead_mask
    provenance, plan = state['provenance'], state['plan']
    pending = plan[len(state['chunks']):]
    for split in ('train', 'val', 'test'):
        units = [unit for unit in pending if unit['split'] == split]
        if not units:
            continue
        rows = rotation[rotation.split == split]
        dataset = ECGDataset(rows.to_dict('records'), data_root=data_root, config=config,
                             label_columns=label_columns(), label_mask_columns=mask_columns(),
                             verify_waveform_hash=True)
        for unit in units:
            features = {lead: [] for lead in LEAD_COUNTS}
            chunk_rows = rows.iloc[unit['start']:unit['stop']]
            chunk_meta = _chunk_metadata(provenance, unit)
            for i in range(unit['start'], unit['stop']):
                item = dataset[i]
                if item['record_key'] != rows.record_key.iloc[i]:
                    raise ValueError('Loader record identity differs from manifest')
                for lead in LEAD_COUNTS:
                    features[lead].append(extract_features(apply_lead_mask(item['waveform'], lead),
                                          item['time_mask'], sample_rate_hz=config['sample_rate_hz']))
            arrays = _chunk_arrays({lead: np.stack(values) for lead, values in features.items()},
                                   chunk_rows, chunk_meta)

            def save_chunk(path):
                with path.open('xb') as stream:
                    np.savez_compressed(stream, **arrays)

            path = publish_file(directory, unit['path'], save_chunk,
                                lambda staged: _read_chunk(staged, chunk_rows, chunk_meta))
            state['chunks'].append(dict(unit, sha256=sha256_file(path)))
            write_json_atomic(directory/'progress.json', state)
            del arrays, features
            print(f"{split}: {unit['stop']}/{len(dataset)} records (chunk committed)", flush=True)
    if state['stage'] == 'extracting':
        state['stage'] = 'assembling'
        write_json_atomic(directory/'progress.json', state)
    for split in ('train', 'val', 'test'):
        rows = rotation[rotation.split == split]
        for lead in LEAD_COUNTS:
            name = f'{split}_{lead}.npz'
            if name in state['artifacts']:
                continue
            # Bound assembly to one [N,120] output plus one small all-lead chunk.
            assembled = np.empty((len(rows), len(feature_names())), dtype=np.float32)
            for unit in (unit for unit in state['chunks'] if unit['split'] == split):
                chunk_rows = rows.iloc[unit['start']:unit['stop']]
                values = _read_chunk(directory/unit['path'], chunk_rows,
                                     _chunk_metadata(provenance, unit), unit['sha256'])
                assembled[unit['start']:unit['stop']] = values[lead]
                del values
            path = publish_file(directory, name,
                                lambda staged: _save_features(staged, assembled, rows,
                                                              dict(metadata, split=split, lead_count=lead)),
                                lambda staged: read_features(staged, rotation, metadata,
                                                             split=split, lead_count=lead))
            state['artifacts'][name] = sha256_file(path)
            write_json_atomic(directory/'progress.json', state)
            del assembled
    if 'cache.json' not in state['artifacts']:
        write_json_atomic(directory/'cache.json', metadata)
        state['artifacts']['cache.json'] = sha256_file(directory/'cache.json')
        write_json_atomic(directory/'progress.json', state)
    # Recheck all published archives before exposing the complete state.
    for split in ('train', 'val', 'test'):
        for lead in LEAD_COUNTS:
            read_features(directory/f'{split}_{lead}.npz', rotation, metadata, split=split, lead_count=lead)
    state['stage'] = 'complete'
    write_json_atomic(directory/'progress.json', state)
    _verify_complete_extraction(directory, metadata)
    (directory/'INCOMPLETE').unlink()
    sync_directory(directory)
    return directory


def _baseline_plan():
    return ([f'model_{lead}' for lead in LEAD_COUNTS] + ['identity']
            + [f'prediction_{split}_{lead}' for split in ('val', 'test') for lead in LEAD_COUNTS]
            + ['evaluation'])


def _baseline_provenance(held_out_dataset, smoke, seed, threshold_policy, metadata, feature_files, cache, rotation):
    from importlib.metadata import version, PackageNotFoundError
    versions = {}
    for name in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'xgboost', 'matplotlib', 'pillow'):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None  # Preserve lazy XGBoost / constant-only fallback.
    files = ['src/baselines/xgboost_baseline.py', 'src/baselines/baseline_progress.py',
             'src/baselines/extraction_progress.py', 'src/baselines/features.py',
             'src/evaluation/results.py', 'src/evaluation/metrics.py',
             'src/evaluation/robustness.py', 'src/evaluation/plots.py',
             'src/data/splits.py', 'src/data/labels.py']
    return dict(held_out_dataset=held_out_dataset, smoke=smoke, seed=seed,
                threshold_policy=threshold_policy, parameters=dict(PARAMETERS),
                features=metadata, feature_files=feature_files,
                cache_json_sha256=sha256_file(cache/'cache.json'),
                label_names=label_columns(), mask_columns=mask_columns(),
                lead_counts=list(LEAD_COUNTS), reload_atol=RELOAD_ATOL,
                ordered_records_sha256=json_digest(json.loads(rotation[
                    ['split', 'record_key', 'record_id', 'dataset', 'physical_sha256',
                     *label_columns(), *mask_columns()]].to_json(orient='records'))),
                data_config=json.loads((ROOT/'configs/data.json').read_text()),
                implementation_sha256={name: sha256_file(ROOT/name) for name in files},
                dependency_versions=versions)


def _expected_support(aligned):
    support = []
    for j, name in enumerate(label_columns()):
        target = aligned['y_true'][aligned['label_mask'][:, j].astype(bool), j]
        if not len(target):
            raise ValueError(f'No observed training labels for {name}')
        positive = int(target.sum())
        support.append(dict(label=name, n_observed=len(target), n_positive=positive,
                            constant_probability=float(target[0]) if positive in (0, len(target)) else None))
    return support


def _validated_model(directory, *, seed, support, xgboost_version):
    info = json.loads((directory/'bundle.json').read_text())
    if (not isinstance(info, dict) or info.get('seed') != seed or info.get('support') != support
            or info.get('xgboost_version') != xgboost_version
            or not isinstance(info.get('models'), list) or len(info['models']) != len(support)):
        raise ValueError('Baseline model seed/support/version mismatch')
    expected_files = {'bundle.json'}
    for j, (entry, counts) in enumerate(zip(info['models'], support)):
        if counts['constant_probability'] is not None:
            if entry != dict(constant=counts['constant_probability']):
                raise ValueError('Baseline constant fallback differs from training labels')
        elif not isinstance(entry, dict) or set(entry) != {'file', 'sha256'} or entry['file'] != f'label_{j}.json':
            raise ValueError('Baseline model file layout mismatch')
        else:
            expected_files.add(entry['file'])
    if set(run_progress.flat_files(directory)) != expected_files:
        raise ValueError('Baseline model directory has missing or extra files')
    return XGBoostBaseline.load(directory)


def _identity_payload(provenance, model_index):
    index = dict(version=1,
                 interpretation='separate model per held-out rotation and lead configuration',
                 lead_models=model_index)
    config = dict(architecture='xgboost', training_strategy='baseline', seed=provenance['seed'],
                  held_out_dataset=provenance['held_out_dataset'], smoke=provenance['smoke'],
                  parameters=provenance['parameters'], baseline_interpretation='separate model per lead configuration',
                  features=provenance['features'], lead_models=model_index,
                  feature_files=provenance['feature_files'], threshold_policy=provenance['threshold_policy'],
                  reload_atol=RELOAD_ATOL, data_config=provenance['data_config'])
    return index, config


def _check_identity(output, provenance, model_index):
    index, config = _identity_payload(provenance, model_index)
    if (json.loads((output/'models/index.json').read_text()) != index
            or json.loads((output/'config.json').read_text()) != config):
        raise ValueError('Baseline model index/config differs from committed models and inputs')
    return experiment_metadata(architecture='xgboost', training_strategy='baseline',
                               held_out_dataset=provenance['held_out_dataset'], seed=provenance['seed'],
                               smoke=provenance['smoke'], checkpoint=output/'models/index.json',
                               config=output/'config.json')


def _check_baseline_prediction(path, *, experiment, rotation, split, lead):
    prediction = load_predictions(path)
    expected = dict(version=1, split=split, lead_count=lead, label_names=label_columns(), experiment=experiment)
    if prediction['metadata'] != expected:
        raise ValueError('Baseline prediction experiment/split/lead mismatch')
    align_predictions(prediction, rotation)


def _prediction_paths(output):
    return [output/'predictions'/f'{split}_{lead}.npz'
            for split in ('val', 'test') for lead in LEAD_COUNTS]


def _check_baseline_evaluation(directory, output, provenance, experiment, rotation):
    expected_files = {'results.csv', 'evaluation.json', 'auroc_vs_leads.png'}
    if set(run_progress.flat_files(directory)) != expected_files:
        raise ValueError('Baseline evaluation directory has missing or extra files')
    from PIL import Image
    try:
        with Image.open(directory/'auroc_vs_leads.png') as plot:
            if plot.format != 'PNG' or min(plot.size) <= 0:
                raise ValueError('Invalid PNG format/dimensions')
            plot.verify()
    except (OSError, SyntaxError, ValueError) as exc:
        raise ValueError('Baseline evaluation plot is not a valid PNG') from exc
    info = json.loads((directory/'evaluation.json').read_text())
    if not isinstance(info, dict):
        raise ValueError('Baseline evaluation metadata must be an object')
    expected = dict(version=1, experiment=experiment, label_names=label_columns(),
                    threshold_policy=provenance['threshold_policy'],
                    threshold_source='development validation only',
                    auprc_convention='non-interpolated average precision',
                    delta_convention='AUROC(current leads) - AUROC(12 leads)',
                    manifest_sha256=provenance['features']['manifest_sha256'],
                    label_map_sha256=provenance['features']['label_map_sha256'],
                    prediction_files=[dict(name=p.name, sha256=sha256_file(p)) for p in _prediction_paths(output)],
                    n_validation=int((rotation.split == 'val').sum()), n_test=int((rotation.split == 'test').sum()))
    if any(info.get(key) != value for key, value in expected.items()):
        raise ValueError('Baseline evaluation provenance differs from verified predictions')
    thresholds = info.get('thresholds')
    if not isinstance(thresholds, dict) or set(thresholds) != set(map(str, LEAD_COUNTS)):
        raise ValueError('Baseline evaluation lacks matching-lead thresholds')
    cutoffs = np.asarray([thresholds[str(lead)] for lead in LEAD_COUNTS], dtype=float)
    if cutoffs.shape != (len(LEAD_COUNTS), len(label_columns())) or not np.isfinite(cutoffs).all() or ((cutoffs < 0) | (cutoffs > 1)).any():
        raise ValueError('Invalid baseline evaluation thresholds')
    rows = run_progress.result_rows(directory/'results.csv')
    classes = {name: {'auroc', 'auprc', 'f1', 'n_observed', 'n_positive', 'n_negative', 'delta_auroc'}
               for name in label_columns()}
    classes['macro'] = {'auroc', 'auprc', 'f1', 'auroc_valid_classes', 'auprc_valid_classes',
                        'f1_valid_classes', 'delta_auroc'}
    expected_keys = {(lead, label, metric) for lead in LEAD_COUNTS for label, metrics in classes.items() for metric in metrics}
    keys = [(row['lead_count'], row['diagnosis'], row['metric']) for row in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected_keys:
        raise ValueError('Baseline result rows have missing/duplicate/unexpected metrics')
    for row in rows:
        fields = dict(architecture='xgboost', training_strategy='baseline',
                      held_out_dataset=provenance['held_out_dataset'], evaluation_split='test',
                      seed=provenance['seed'], threshold_policy=provenance['threshold_policy'],
                      threshold_source='val' if row['metric'] == 'f1' else '',
                      checkpoint_sha256=experiment['checkpoint_sha256'], config_sha256=experiment['config_sha256'])
        if any(row[key] != value for key, value in fields.items()) or np.isinf(row['value']):
            raise ValueError('Baseline result row provenance/value mismatch')
    return rows


def _validate_baseline_units(output, state, provenance, rotation, cached):
    """Validate layout and every committed artifact before recovery mutations."""
    all_files = {}
    for unit in state['units']:
        name, files = unit['name'], set(unit['files'])
        if name.startswith('model_'):
            lead = int(name.split('_')[1])
            prefix = f'models/lead_{lead}/'
            allowed = {prefix+'bundle.json', *(prefix+f'label_{j}.json' for j in range(len(label_columns())))}
            if prefix+'bundle.json' not in files or not files <= allowed:
                raise ValueError('Baseline model unit files mismatch')
        else:
            if unit['details']:
                raise ValueError('Unexpected baseline unit details')
            if name == 'identity':
                allowed = {'models/index.json', 'config.json'}
            elif name == 'evaluation':
                allowed = {'evaluation/results.csv', 'evaluation/evaluation.json', 'evaluation/auroc_vs_leads.png'}
            else:
                _, split, lead = name.split('_')
                allowed = {f'predictions/{split}_{lead}.npz'}
            if files != allowed:
                raise ValueError('Baseline unit artifact coverage mismatch')
        all_files.update(unit['files'])
    candidates = run_progress.inventory(output, lead_counts=LEAD_COUNTS, num_labels=len(label_columns()),
                                        prediction_names={path.name for path in _prediction_paths(output)},
                                        committed=set(all_files))
    run_progress.verify_hashes(output, all_files)
    models, model_index, experiment, rows = {}, [], None, None
    for unit in state['units']:
        name = unit['name']
        if name.startswith('model_'):
            lead = int(name.split('_')[1])
            support = _expected_support(cached['train', lead][1])
            details = unit['details']
            if (set(details) != {'lead_count', 'bundle', 'bundle_sha256', 'training_support', 'reload_max_abs_error'}
                    or type(details['lead_count']) is not int or details['lead_count'] != lead
                    or details['bundle'] != f'models/lead_{lead}/bundle.json'
                    or details['bundle_sha256'] != unit['files'][details['bundle']]
                    or details['training_support'] != support
                    or type(details['reload_max_abs_error']) not in (int, float)
                    or not np.isfinite(details['reload_max_abs_error'])
                    or not 0 <= details['reload_max_abs_error'] <= RELOAD_ATOL):
                raise ValueError('Baseline model unit metadata differs from training provenance')
            directory = output/f'models/lead_{lead}'
            if {f'models/lead_{lead}/{key}': value for key, value in run_progress.flat_files(directory).items()} != unit['files']:
                raise ValueError('Baseline model unit directory coverage mismatch')
            models[lead] = _validated_model(directory, seed=provenance['seed'], support=support,
                                            xgboost_version=provenance['dependency_versions']['xgboost'])
            model_index.append(details)
        elif name == 'identity':
            experiment = _check_identity(output, provenance, model_index)
        elif name == 'evaluation':
            rows = _check_baseline_evaluation(output/'evaluation', output, provenance, experiment, rotation)
        else:
            _, split, lead = name.split('_')
            _check_baseline_prediction(output/f'predictions/{split}_{lead}.npz', experiment=experiment,
                                        rotation=rotation, split=split, lead=int(lead))
    return candidates, models, model_index, experiment, rows


def run_baseline(*, held_out_dataset, smoke, seed, feature_dir, output_dir, threshold_policy, resume=False):
    """Fit one fixed XGBoost baseline per lead -> reload -> matched-lead evaluation."""
    from src.evaluation.results import THRESHOLD_POLICIES
    if threshold_policy not in THRESHOLD_POLICIES:
        raise ValueError('Choose explicit F1 threshold policy')
    if type(resume) is not bool:
        raise ValueError('resume must be bool')
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError('seed must be an integer in [0,2**31)')
    rotation = _rotation(dict(held_out_dataset=held_out_dataset, smoke=smoke))
    metadata = cache_metadata(held_out_dataset, smoke)
    cache = Path(feature_dir)
    if (cache/'INCOMPLETE').exists() or json.loads((cache/'cache.json').read_text()) != metadata:
        raise ValueError('Feature extraction incomplete or cache provenance changed')
    _verify_complete_extraction(cache, metadata)

    # Validate all 15 train/val/test caches before fitting anything. Only matching
    # train_L features are supplied to the lead-L model fit.
    cached = {}
    feature_files = []
    for split in ('train', 'val', 'test'):
        for lead in LEAD_COUNTS:
            path = cache/f'{split}_{lead}.npz'
            digest = sha256_file(path)
            cached[split, lead] = read_features(path, rotation, metadata, split=split, lead_count=lead)
            if sha256_file(path) != digest:
                raise ValueError('Feature cache changed while being read')
            feature_files.append(dict(name=path.name, sha256=digest))

    provenance = _baseline_provenance(held_out_dataset, smoke, seed, threshold_policy, metadata,
                                      feature_files, cache, rotation)
    output = Path(output_dir)
    if resume:
        if output.is_symlink() or not output.is_dir():
            raise ValueError('Resume requires an existing baseline directory, not a symlink')
    else:
        output.mkdir(parents=True, exist_ok=False)
        sync_directory(output.parent)
    with extraction_lock(output, create=not resume, workflow='baseline'):
        if resume:
            state = run_progress.read_state(output/'progress.json', provenance, _baseline_plan())
            candidates, models, model_index, experiment, rows = _validate_baseline_units(output, state, provenance, rotation, cached)
            if state['stage'] != 'complete' and not (output/'INCOMPLETE').exists():
                write_json_atomic(output/'INCOMPLETE', dict(message='Baseline run incomplete.'))
            quarantine_uncommitted(output, candidates, workflow='baseline')
            if state['stage'] == 'complete':
                if (output/'INCOMPLETE').exists():
                    (output/'INCOMPLETE').unlink()
                    sync_directory(output)
                print('Baseline already complete; verified saved models, predictions and evaluation.', flush=True)
                return rows
        else:
            write_json_atomic(output/'INCOMPLETE', dict(message='Baseline run incomplete.'))
            state = dict(version=1, workflow='xgboost-baseline', stage='running', provenance=provenance,
                         plan=_baseline_plan(), units=[])
            write_json_atomic(output/'progress.json', state)
            models, model_index, experiment = {}, [], None
        return _continue_baseline(output, state, cached, rotation, cache, models, model_index, experiment)


def _continue_baseline(output, state, cached, rotation, cache, models, model_index, experiment):
    provenance = state['provenance']

    def commit(name, paths, details=None):
        state['units'].append(dict(name=name, files={path.relative_to(output).as_posix(): sha256_file(path)
                                                     for path in paths}, details=details or {}))
        write_json_atomic(output/'progress.json', state)

    for lead in LEAD_COUNTS:
        if lead in models:
            continue
        train_x, train = cached['train', lead]
        model = XGBoostBaseline(seed=provenance['seed']).fit(train_x, train['y_true'], train['label_mask'])
        verified = {}

        def validate_saved(directory):
            reloaded = _validated_model(directory, seed=provenance['seed'], support=model.support,
                                         xgboost_version=provenance['dependency_versions']['xgboost'])
            verified['error'] = check_reload_predictions(model.predict_proba(train_x), reloaded.predict_proba(train_x))
            verified['model'] = reloaded

        model_dir = run_progress.publish_directory(output, f'models/lead_{lead}', model.save, validate_saved)
        details = dict(lead_count=lead, bundle=f'models/lead_{lead}/bundle.json',
                       bundle_sha256=sha256_file(model_dir/'bundle.json'), training_support=model.support,
                       reload_max_abs_error=verified['error'])
        commit(f'model_{lead}', [model_dir/name for name in run_progress.flat_files(model_dir)], details)
        models[lead] = verified['model']
        model_index.append(details)
    committed = {unit['name'] for unit in state['units']}
    if 'identity' not in committed:
        index, config = _identity_payload(provenance, model_index)
        paths = []
        for name, value in [('models/index.json', index), ('config.json', config)]:
            def validate_json(path):
                if json.loads(path.read_text()) != value:
                    raise ValueError('Staged baseline index/config mismatch')
            paths.append(publish_file(output, name,
                                      lambda path: path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n'),
                                      validate_json))
        experiment = _check_identity(output, provenance, model_index)
        commit('identity', paths)
    for split in ('val', 'test'):
        for lead in LEAD_COUNTS:
            unit = f'prediction_{split}_{lead}'
            if unit in committed:
                continue
            features, aligned = cached[split, lead]
            prediction = dict(aligned, y_prob=models[lead].predict_proba(features), lead_count=lead)
            path = publish_file(output, f'predictions/{split}_{lead}.npz',
                                lambda staged: save_predictions(staged, prediction, split=split, experiment=experiment),
                                lambda staged: _check_baseline_prediction(staged, experiment=experiment,
                                                                         rotation=rotation, split=split, lead=lead))
            commit(unit, [path])
    if 'evaluation' not in committed:
        def write_evaluation(directory):
            rows = evaluate_files(_prediction_paths(output), directory, threshold_policy=provenance['threshold_policy'])
            from src.evaluation.plots import plot_results
            plot_results(rows, directory/'auroc_vs_leads.png',
                         title=f"XGBoost — {provenance['held_out_dataset']} — {'Smoke subset' if provenance['smoke'] else 'Full frozen split'}")

        evaluation = run_progress.publish_directory(output, 'evaluation', write_evaluation,
                                                     lambda directory: _check_baseline_evaluation(directory, output, provenance, experiment, rotation))
        commit('evaluation', [evaluation/name for name in run_progress.flat_files(evaluation)])
    # Revalidate persisted commits and inputs before exposing completion.
    saved = run_progress.read_state(output/'progress.json', provenance, _baseline_plan())
    _, _, _, _, rows = _validate_baseline_units(output, saved, provenance, rotation, cached)
    run_progress.verify_hashes(cache, {item['name']: item['sha256'] for item in provenance['feature_files']})
    run_progress.verify_hashes(cache, {'cache.json': provenance['cache_json_sha256']})
    state['stage'] = 'complete'
    write_json_atomic(output/'progress.json', state)
    (output/'INCOMPLETE').unlink()
    sync_directory(output)
    return rows
