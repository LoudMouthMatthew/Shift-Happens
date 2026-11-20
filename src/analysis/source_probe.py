"""Person 4: fixed-checkpoint, development-only dataset-source probe.

No deep weights, source splits, lead masks, or diagnosis metrics are changed.
Source targets come ONLY from a manifest join after embedding generation. This
is a descriptive source-identifiability analysis, not a memorization test.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.preprocessing import StandardScaler

from src.data.labels import DATASETS, sha256_file
from src.baselines.features import LEAD_NAMES as CANONICAL_LEAD_NAMES
from src.data.splits import SPLITS_DIR, load_rotation, rotation_filename


ROOT = Path(__file__).resolve().parents[2]
# Scalar metadata only; actual masking/lead names remain owned by E/C.
LEAD_COUNTS = (12, 6, 4, 3, 2)
REPRESENTATION = 'pooled_pre_dropout_v1'
PROTOCOL = 'canonical-development-train-to-val-v1'
PARAMETERS = dict(C=1.0, solver='lbfgs', max_iter=1000, tol=1e-4,
                  fit_intercept=True, class_weight=None)


@dataclass(frozen=True)
class EmbeddingBundle:
    embeddings: np.ndarray
    record_keys: tuple[str, ...]
    metadata: dict


@dataclass(frozen=True)
class ProbeResult:
    report: dict
    record_keys: tuple[str, ...]
    y_true: np.ndarray
    y_prob: np.ndarray
    y_pred: np.ndarray


def _seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer in [0,2**32)')


def _digest(value, field, length=64):
    if not isinstance(value, str) or len(value) != length or any(c not in '0123456789abcdef' for c in value):
        raise ValueError(f'{field} must be a {length}-character lowercase hex digest')


def _config(text):
    try:
        config = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise ValueError('Resolved config must be a JSON object') from exc
    if not isinstance(config, dict):
        raise ValueError('Resolved config must be a JSON object')
    arch = config.get('architecture')
    arch = 'residual_cnn' if arch == 'rescnn' else arch
    if arch not in ('residual_cnn', 'waveform_transformer'):
        raise ValueError('Unsupported backbone architecture')
    if config.get('training_strategy') not in ('standard', 'structured_lead_dropout'):
        raise ValueError('Invalid backbone training_strategy')
    if config.get('holdout_dataset') not in DATASETS or type(config.get('smoke')) is not bool:
        raise ValueError('Config needs held-out dataset and explicit smoke bool')
    _seed(config.get('seed'))
    model = config.get('model', {})
    try:
        width = model.get('channels', [64, 128, 256, 256])[-1] if arch == 'residual_cnn' else model.get('d_model', 128)
    except (AttributeError, IndexError, TypeError) as exc:
        raise ValueError('Invalid model representation dimension') from exc
    if type(width) is not int or width < 1:
        raise ValueError('Invalid model representation dimension')
    return config, arch, width


def _artifact_hashes(held_out, smoke):
    files = dict(manifest_sha256=SPLITS_DIR / rotation_filename(held_out, smoke),
                 split_meta_sha256=SPLITS_DIR / 'split_meta.json',
                 label_map_sha256=ROOT / 'manifests/labels/label_map.json',
                 preprocessing_config_sha256=ROOT / 'configs/data.json',
                 lead_mask_code_sha256=ROOT / 'src/masking/lead_masks.py')
    return {name: sha256_file(path) for name, path in files.items()}


def _validate_runtime(config, artifacts):
    runtime = config.get('runtime')
    if not isinstance(runtime, dict):
        raise ValueError('Use the resolved run config with runtime provenance')
    for field in ('manifest_sha256', 'label_map_sha256'):
        if runtime.get(field) != artifacts[field]:
            raise ValueError(f'Original backbone runtime {field} differs from frozen artifact')


def make_provenance(checkpoint_path, config_path, *, source_commit):
    """Hash actual checkpoint/config files; caller must load that checkpoint.

    Uses the selected run's resolved JSON config, not a model-only YAML template.
    This cannot authenticate model-to-file association or an operator's claims.
    The source commit records the extraction code, which may differ from the
    original frozen-production commit stored in the resolved config/checkpoint.
    """
    _digest(source_commit, 'source_commit', 40)
    text = Path(config_path).read_bytes().decode('utf-8')
    config, arch, width = _config(text)
    artifacts = _artifact_hashes(config['holdout_dataset'], config['smoke'])
    _validate_runtime(config, artifacts)
    return dict(schema_version=1, architecture=arch, training_strategy=config['training_strategy'],
                held_out_dataset=config['holdout_dataset'], backbone_seed=config['seed'], smoke=config['smoke'],
                source_commit=source_commit, checkpoint_sha256=sha256_file(checkpoint_path),
                config_text=text, config_sha256=hashlib.sha256(text.encode()).hexdigest(),
                feature_dim=width, **artifacts)


def _validate_metadata(meta, *, current_artifacts=True):
    if not isinstance(meta, dict) or meta.get('schema_version') != 1:
        raise ValueError('Unsupported embedding metadata schema')
    _digest(meta.get('source_commit'), 'source_commit', 40)
    for field in ('checkpoint_sha256', 'config_sha256', 'manifest_sha256', 'split_meta_sha256',
                  'label_map_sha256', 'preprocessing_config_sha256', 'lead_mask_code_sha256'):
        _digest(meta.get(field), field)
    text = meta.get('config_text')
    if not isinstance(text, str) or hashlib.sha256(text.encode()).hexdigest() != meta['config_sha256']:
        raise ValueError('Config text/hash mismatch')
    config, arch, width = _config(text)
    _validate_runtime(config, _artifact_hashes(config['holdout_dataset'], config['smoke']))
    expected = dict(architecture=arch, training_strategy=config['training_strategy'],
                    held_out_dataset=config['holdout_dataset'], backbone_seed=config['seed'],
                    smoke=config['smoke'], feature_dim=width)
    for field, value in expected.items():
        if type(meta.get(field)) is not type(value) or meta[field] != value:
            raise ValueError(f'Embedding metadata/config mismatch: {field}')
    if meta.get('split') not in ('train', 'val'):
        raise ValueError('Probe bundles may contain development train or val only')
    if type(meta.get('lead_count')) is not int or meta['lead_count'] not in LEAD_COUNTS:
        raise ValueError('Unsupported lead condition')
    names = meta.get('lead_names')
    if (not isinstance(names, list) or len(names) != meta['lead_count']
            or any(not isinstance(x, str) or not x or x.strip() != x for x in names)
            or len(set(names)) != len(names)):
        raise ValueError('Invalid lead_names metadata')
    if (any(name not in CANONICAL_LEAD_NAMES for name in names)
            or names != [name for name in CANONICAL_LEAD_NAMES if name in names]):
        raise ValueError('lead_names must follow canonical order')
    if meta.get('representation') != REPRESENTATION:
        raise ValueError('Unsupported embedding representation')
    if current_artifacts:
        for field, digest in _artifact_hashes(meta['held_out_dataset'], meta['smoke']).items():
            if meta[field] != digest:
                raise ValueError(f'Embedding provenance differs from current frozen artifact: {field}')


def _validate_bundle(bundle):
    _validate_metadata(bundle.metadata)
    values = bundle.embeddings
    if hasattr(values, 'detach'):
        values = values.detach().cpu().numpy()
    try:
        raw = np.asarray(values)
        if raw.dtype.kind not in 'fiu':
            raise ValueError('Embeddings must use a real numeric dtype')
        x = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError('Embeddings must be numeric') from exc
    keys = bundle.record_keys
    if isinstance(keys, (str, bytes)):
        raise ValueError('record_keys must be a vector')
    keys = tuple(keys)
    if (not keys or any(not isinstance(k, (str, np.str_)) or not k or k.strip() != k
                        or '/' not in k or not all(k.split('/', 1)) for k in keys)
            or len(set(keys)) != len(keys)):
        raise ValueError('record_keys must be unique dataset-qualified strings')
    if x.shape != (len(keys), bundle.metadata['feature_dim']) or not np.isfinite(x).all():
        raise ValueError('Expected finite embeddings [N,D] matching IDs and model dimension')
    return x, keys


def bundle_from_result(result, *, split, provenance):
    """Copy C's public EmbeddingResult, validating E's official lead metadata.

    Requires C's merged interface and existing torch dependency. Source labels
    are intentionally not an argument. Use original full-lead waveforms with C.
    Pure saved-bundle analysis does not import torch or WFDB.
    """
    from src.masking.lead_masks import LEAD_CONFIGS
    if (type(result.lead_count) is not int or result.lead_count not in LEAD_CONFIGS
            or tuple(result.lead_names) != tuple(LEAD_CONFIGS[result.lead_count])):
        raise ValueError('Embedding result differs from official shared lead condition')
    values = result.embeddings
    if hasattr(values, 'detach'):
        values = values.detach().cpu().numpy()
    bundle = EmbeddingBundle(np.array(values, dtype=np.float64, copy=True), tuple(result.record_keys),
                             dict(provenance, split=split, lead_count=result.lead_count,
                                  lead_names=list(result.lead_names), representation=result.representation))
    _validate_bundle(bundle)
    return bundle


def save_bundle(path, bundle):
    """Safe immutable NPZ. Directly constructed bundles are a trusted producer API.

    Only bundle_from_result checks exact official lead-name combinations; generic
    readers check the producer's stored names/lead count and compare both inputs.
    Metadata is provenance, not cryptographic authentication of model execution.
    """
    x, keys = _validate_bundle(bundle)
    path = Path(path)
    if path.suffix != '.npz':
        raise ValueError('Embedding bundle filename must end in .npz')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.savez_compressed(stream, embeddings=x, record_keys=np.asarray(keys, dtype=str),
                            metadata=json.dumps(bundle.metadata, sort_keys=True, allow_nan=False))


def load_bundle(path):
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {'embeddings', 'record_keys', 'metadata'}:
            raise ValueError('Unexpected embedding archive fields')
        keys = archive['record_keys']
        if keys.ndim != 1 or keys.dtype.kind not in 'US':
            raise ValueError('Archived record keys must be a string vector')
        bundle = EmbeddingBundle(archive['embeddings'].copy(), tuple(keys.tolist()),
                                 json.loads(str(archive['metadata'].item())))
    _validate_bundle(bundle)
    return bundle


def _validate_rotation(rotation, held_out):
    required = ['record_key', 'record_id', 'dataset', 'split', 'group_id', 'patient_id', 'physical_sha256']
    if rotation.empty or any(c not in rotation for c in required):
        raise ValueError('Incomplete authoritative rotation manifest')
    frame = rotation.copy()
    for column in required:
        if not frame[column].map(lambda v: isinstance(v, str)).all():
            raise ValueError(f'Manifest column {column} must contain strings, not missing values')
    if frame.record_key.duplicated().any() or (frame.record_id == '').any():
        raise ValueError('Duplicate or empty manifest identity')
    if not np.array_equal(frame.record_key, frame.dataset + '/' + frame.record_id):
        raise ValueError('Manifest record identity mismatch')
    if not set(frame.dataset).issubset(DATASETS) or set(frame.split) != {'train', 'val', 'test'}:
        raise ValueError('Unrecognized dataset/split or missing manifest partition')
    if not np.array_equal(frame.dataset == held_out, frame.split == 'test'):
        raise ValueError('Held-out source must occur only and entirely in test')
    for column in ('training_eligible', 'signal_eligible'):
        if column in frame and not (frame[column] == '1').all():
            raise ValueError('Manifest includes an ineligible record')
    if (frame.group_id == '').any() or (frame.physical_sha256 == '').any():
        raise ValueError('Group IDs and physical waveform hashes are required')
    for column in ('group_id', 'patient_id', 'physical_sha256'):
        known = frame[frame[column] != '']
        fields = ['dataset', column] if column != 'physical_sha256' else [column]
        if (known.groupby(fields)['split'].nunique() > 1).any():
            raise ValueError(f'{column} leakage across manifest partitions')
    classes = [source for source in DATASETS if source != held_out]
    for split in ('train', 'val'):
        if set(frame.loc[frame.split == split, 'dataset']) != set(classes):
            raise ValueError('Every development source needs train and validation examples')
    return frame, classes


def _align(bundle, frame, split, classes):
    x, keys = _validate_bundle(bundle)
    if bundle.metadata['split'] != split:
        raise ValueError('Wrong bundle split')
    rows = frame[frame.split == split].sort_values('record_key', kind='stable')
    if set(keys) != set(rows.record_key):
        raise ValueError('Exact manifest record coverage required; missing/extra/held-out IDs')
    lookup = {key: i for i, key in enumerate(keys)}
    x = x[[lookup[key] for key in rows.record_key]].copy()
    y = np.asarray([classes.index(source) for source in rows.dataset], dtype=np.int64)
    return x, y, tuple(rows.record_key), rows


def _scores(y, predicted, classes):
    labels = list(range(len(classes)))
    recalls = recall_score(y, predicted, labels=labels, average=None, zero_division=0)
    return dict(accuracy=float(accuracy_score(y, predicted)),
                balanced_accuracy=float(balanced_accuracy_score(y, predicted)),
                macro_f1=float(f1_score(y, predicted, labels=labels, average='macro', zero_division=0)),
                confusion_matrix=confusion_matrix(y, predicted, labels=labels).tolist(),
                per_source_recall=dict(zip(classes, map(float, recalls))))


def _keys_digest(keys):
    return hashlib.sha256(json.dumps(list(keys), separators=(',', ':')).encode()).hexdigest()


def fit_source_probe(train_bundle, val_bundle, rotation, *, seed=42):
    """Fit only canonical development train; evaluate only canonical val.

    This is a frozen-backbone diagnostic: its original training records are
    reused, and canonical val was used for backbone checkpoint selection.
    Nothing is tuned on val. The outer held-out source is excluded completely.
    rotation is an injected read-only manifest for local fixture tests; the CLI
    always obtains it from B's frozen load_rotation API.
    """
    _seed(seed)
    _validate_bundle(train_bundle); _validate_bundle(val_bundle)
    left = {k: v for k, v in train_bundle.metadata.items() if k != 'split'}
    right = {k: v for k, v in val_bundle.metadata.items() if k != 'split'}
    if left != right:
        raise ValueError('Incompatible embedding checkpoint/config/lead/representation provenance')
    frame, classes = _validate_rotation(rotation, left['held_out_dataset'])
    x_train, y_train, train_keys, train_rows = _align(train_bundle, frame, 'train', classes)
    x_val, y_val, val_keys, val_rows = _align(val_bundle, frame, 'val', classes)
    # Fitting completes before any evaluation features/labels are passed to metrics.
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(x_train)
    model = LogisticRegression(**PARAMETERS, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(train_scaled, y_train)
    scaled_val = scaler.transform(x_val)
    predicted = model.predict(scaled_val)
    probabilities = model.predict_proba(scaled_val)
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1)):
        raise ValueError('Probe produced invalid probabilities')
    counts = np.bincount(y_train, minlength=len(classes))
    majority_index = int(np.argmax(counts))  # Stable ties follow frozen DATASETS order.
    majority = _scores(y_val, np.full(len(y_val), majority_index), classes)
    majority['source'] = classes[majority_index]
    import sklearn
    report = dict(schema_version=1, protocol=PROTOCOL, provenance=left,
                  source_classes=classes, probe_seed=seed, primary_metric='balanced_accuracy',
                  metrics=_scores(y_val, predicted, classes), majority_baseline=majority,
                  uniform_chance=dict(expected_accuracy=1/len(classes), n_classes=len(classes)),
                  train_source_counts={c: int((train_rows.dataset == c).sum()) for c in classes},
                  eval_source_counts={c: int((val_rows.dataset == c).sum()) for c in classes},
                  n_train=len(y_train), n_eval=len(y_val),
                  train_record_keys_sha256=_keys_digest(train_keys), eval_record_keys_sha256=_keys_digest(val_keys),
                  scaler=dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), var=scaler.var_.tolist()),
                  model=dict(parameters=dict(PARAMETERS, random_state=seed), classes=model.classes_.tolist(),
                             coef=model.coef_.tolist(), intercept=model.intercept_.tolist(), n_iter=model.n_iter_.tolist()),
                  versions=dict(numpy=np.__version__, scikit_learn=sklearn.__version__),
                  analysis_code_sha256=sha256_file(__file__),
                  leakage_checks=dict(record_identity=True, group_id=True, known_patient_id=True,
                                      physical_sha256=True, held_out_excluded=True,
                                      known_patient_records_train=int((train_rows.patient_id != '').sum()),
                                      known_patient_records_eval=int((val_rows.patient_id != '').sum()),
                                      patient_limit='Only recorded patient IDs checked; no cross-source patient crosswalk or near-duplicate guarantee.'),
                  interpretation='Source information accessible to this fixed probe; not proof of record memorization or causality.',
                  exposure='Backbone trained on canonical train and selected using canonical val. Probe validation is not an untouched representation-selection test.')
    return ProbeResult(report, val_keys, y_val.copy(), probabilities.copy(), predicted.copy())


def run_source_probe(train_path, val_path, output_dir, *, seed=42):
    """Read verified saved bundles and B's frozen rotation; write a separate report."""
    if Path(output_dir).exists():
        raise FileExistsError(output_dir)
    train, val = load_bundle(train_path), load_bundle(val_path)
    meta = train.metadata
    rotation = load_rotation(meta['held_out_dataset'], smoke=meta['smoke'])
    result = fit_source_probe(train, val, rotation, seed=seed)
    report = result.report
    report['embedding_files'] = dict(train_sha256=sha256_file(train_path), val_sha256=sha256_file(val_path))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'INCOMPLETE').write_text('Probe output is incomplete until this marker is removed.\n')
    with (output / 'evaluation_predictions.npz').open('xb') as stream:
        np.savez_compressed(stream, record_keys=np.asarray(result.record_keys, dtype=str),
                            source_classes=np.asarray(report['source_classes']), y_true=result.y_true,
                            y_prob=result.y_prob, y_pred=result.y_pred)
    (output / 'report.json').write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n')
    (output / 'INCOMPLETE').unlink()
    return result
