"""Person F baseline: fixed features, independent binary XGBoosts, frozen splits.

No hyperparameter search, early stopping, resplitting or test-based tuning.
Imports torch/WFDB/XGBoost lazily so pure feature/cache tests run without them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.baselines.features import FEATURE_VERSION, extract_features, feature_names
from src.data.splits import (SPLITS_DIR, label_columns, mask_columns, rotation_filename)
from src.evaluation.metrics import _inputs
from src.evaluation.results import (_keys, _strings, _rotation, align_predictions, evaluate_files,
                                    experiment_metadata, save_predictions, sha256_file, LEAD_COUNTS)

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


def extract_cache(*, held_out_dataset, smoke, data_root, output_dir):
    """Load each raw record ONCE using A; cache all five fixed lead conditions.

    Every manifest row must succeed. Errors abort; records are never skipped.
    Train/val/test each contain 12/6/4/3/2-lead feature caches so the final
    proposal-matched baseline can fit one independent model per lead condition.
    A's audited raw waveform hash verification remains enabled.
    """
    from src.data.loader import ECGDataset
    from src.data.preprocessing import load_config
    from src.masking.lead_masks import apply_lead_mask, DEFAULT_LEAD_CONFIGURATIONS
    if tuple(DEFAULT_LEAD_CONFIGURATIONS) != LEAD_COUNTS:
        raise ValueError('E evaluation lead contract changed')
    rotation = _rotation(dict(held_out_dataset=held_out_dataset, smoke=smoke))
    config = load_config()
    metadata = cache_metadata(held_out_dataset, smoke)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    (directory/'INCOMPLETE').write_text('Extraction incomplete; do not use this directory.\n')
    for split in ('train', 'val', 'test'):
        rows = rotation[rotation.split == split]
        dataset = ECGDataset(rows.to_dict('records'), data_root=data_root, config=config,
                             label_columns=label_columns(), label_mask_columns=mask_columns(),
                             verify_waveform_hash=True)
        features = {lead: [] for lead in LEAD_COUNTS}
        for i in range(len(dataset)):
            item = dataset[i]
            if item['record_key'] != rows.record_key.iloc[i]:
                raise ValueError('Loader record identity differs from manifest')
            for lead in LEAD_COUNTS:
                features[lead].append(extract_features(apply_lead_mask(item['waveform'], lead),
                                      item['time_mask'], sample_rate_hz=config['sample_rate_hz']))
            if (i+1) % 100 == 0 or i+1 == len(dataset):
                print(f'{split}: {i+1}/{len(dataset)} records', flush=True)
        for lead in LEAD_COUNTS:
            _save_features(directory/f'{split}_{lead}.npz', np.stack(features[lead]), rows,
                           dict(metadata, split=split, lead_count=lead))
    (directory/'cache.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (directory/'INCOMPLETE').unlink()
    return directory


def run_baseline(*, held_out_dataset, smoke, seed, feature_dir, output_dir, threshold_policy):
    """Fit one fixed XGBoost baseline per lead -> reload -> matched-lead evaluation."""
    from src.evaluation.results import THRESHOLD_POLICIES
    if threshold_policy not in THRESHOLD_POLICIES:
        raise ValueError('Choose explicit F1 threshold policy')
    rotation = _rotation(dict(held_out_dataset=held_out_dataset, smoke=smoke))
    metadata = cache_metadata(held_out_dataset, smoke)
    cache = Path(feature_dir)
    if (cache/'INCOMPLETE').exists() or json.loads((cache/'cache.json').read_text()) != metadata:
        raise ValueError('Feature extraction incomplete or cache provenance changed')

    # Validate all 15 train/val/test caches before fitting anything. Only matching
    # train_L features are supplied to the lead-L model fit.
    cached = {}
    paths = []
    for split in ('train', 'val', 'test'):
        for lead in LEAD_COUNTS:
            path = cache/f'{split}_{lead}.npz'
            cached[split, lead] = read_features(path, rotation, metadata, split=split, lead_count=lead)
            paths.append(path)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output/'INCOMPLETE').write_text('Baseline run incomplete.\n')

    models = {}
    model_index = []
    for lead in LEAD_COUNTS:
        train_x, train = cached['train', lead]
        model = XGBoostBaseline(seed=seed).fit(train_x, train['y_true'], train['label_mask'])
        model_dir = output/'models'/f'lead_{lead}'
        bundle = model.save(model_dir)
        reloaded = XGBoostBaseline.load(model_dir)
        reload_error = check_reload_predictions(model.predict_proba(train_x), reloaded.predict_proba(train_x))
        models[lead] = reloaded
        model_index.append(dict(
            lead_count=lead,
            bundle=str(bundle.relative_to(output)),
            bundle_sha256=sha256_file(bundle),
            training_support=model.support,
            reload_max_abs_error=reload_error,
        ))

    # One aggregate checkpoint index transitively pins all five independent
    # lead-specific model bundles while keeping one evaluation experiment identity.
    index_path = output/'models'/'index.json'
    index_path.write_text(json.dumps(dict(
        version=1,
        interpretation='separate model per held-out rotation and lead configuration',
        lead_models=model_index,
    ), indent=2, allow_nan=False)+'\n')

    resolved = dict(architecture='xgboost', training_strategy='baseline', seed=seed,
                    held_out_dataset=held_out_dataset, smoke=smoke, parameters=PARAMETERS,
                    baseline_interpretation='separate model per lead configuration',
                    features=metadata, lead_models=model_index,
                    feature_files=[dict(name=p.name, sha256=sha256_file(p)) for p in paths],
                    threshold_policy=threshold_policy, reload_atol=RELOAD_ATOL,
                    data_config=json.loads((ROOT/'configs/data.json').read_text()))
    config = output/'config.json'
    config.write_text(json.dumps(resolved, indent=2, allow_nan=False)+'\n')
    experiment = experiment_metadata(architecture='xgboost', training_strategy='baseline',
                                    held_out_dataset=held_out_dataset, seed=seed, smoke=smoke,
                                    checkpoint=index_path, config=config)

    prediction_paths = []
    for split in ('val', 'test'):
        for lead in LEAD_COUNTS:
            features, aligned = cached[split, lead]
            path = output/'predictions'/f'{split}_{lead}.npz'
            prediction = dict(aligned, y_prob=models[lead].predict_proba(features), lead_count=lead)
            save_predictions(path, prediction, split=split, experiment=experiment)
            prediction_paths.append(path)

    rows = evaluate_files(prediction_paths, output/'evaluation', threshold_policy=threshold_policy)
    from src.evaluation.plots import plot_results
    plot_results(rows, output/'evaluation/auroc_vs_leads.png',
                 title=f"XGBoost — {held_out_dataset} — {'Smoke subset' if smoke else 'Full frozen split'}")
    (output/'INCOMPLETE').unlink()
    return rows
