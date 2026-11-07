"""Person A: WFDB physical scaling, named leads, centering and padding.

Adapted from the validated ecg_pipeline/signals.py. No labels, splits or masks.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import wfdb

LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']


def load_config(path=None):
    path = Path(path) if path else Path(__file__).resolve().parents[2] / 'configs/data.json'
    return json.loads(path.read_text())


def canonical_record(relative_header, data_root, digital=False):
    """Return metadata and canonical [time,lead] physical mV (or digital counts)."""
    root = Path(data_root).expanduser().resolve()
    path = (root / relative_header).resolve()
    if not path.is_relative_to(root) or Path(relative_header).is_absolute():
        raise ValueError('Record path must be relative to the data root')
    rec = wfdb.rdrecord(str(path.with_suffix('')), physical=not digital)
    if len(rec.sig_name) != 12 or set(rec.sig_name) != set(LEADS):
        raise ValueError('Expected each of the 12 standard lead names exactly once')
    order = [rec.sig_name.index(name) for name in LEADS]
    gains = np.asarray(rec.adc_gain, dtype=float)[order]
    baselines = np.asarray(rec.baseline, dtype=float)[order]
    if not np.isfinite(gains).all() or (gains <= 0).any() or not np.isfinite(baselines).all():
        raise ValueError('Invalid gain or baseline')
    factors = np.array([{'mv': 1., 'uv': .001, 'µv': .001, 'v': 1000.}.get(rec.units[i].lower(), np.nan) for i in order])
    if not np.isfinite(factors).all():
        raise ValueError('Unsupported physical units')
    signal = (np.asarray(rec.d_signal[:, order]) if digital else
              np.asarray(rec.p_signal[:, order] * factors, dtype=np.float64))
    if signal.shape != (rec.sig_len, 12):
        raise ValueError('Waveform/header shape mismatch')
    return rec, signal


def physical_sha256(signal, fs):
    """Canonical physical-sample hash compatible with the existing audit."""
    if not np.isfinite(signal).all():
        raise ValueError('Non-finite waveform')
    canonical = np.rint(signal * 1e6).astype('<i8')
    return hashlib.sha256(f'{float(fs)}|{canonical.shape}|'.encode() + canonical.tobytes()).hexdigest()


def preprocess(signal, fs, config=None):
    """Return float32 [12,5000] and bool [5000] valid-time mask; no resampling."""
    config = load_config() if config is None else config
    signal = np.asarray(signal, dtype=np.float64)
    wanted = int(config['sample_rate_hz'] * config['duration_seconds'])
    if fs != config['sample_rate_hz']:
        raise ValueError('Unexpected sampling rate; no implicit resampling')
    if signal.ndim != 2 or signal.shape[1] != 12 or not 0 < len(signal) <= wanted:
        raise ValueError('Invalid length or lead dimension')
    if not np.isfinite(signal).all():
        raise ValueError('Non-finite waveform; no imputation')
    if (signal.std(axis=0) < config['flat_std_threshold_mV']).any():
        raise ValueError('Flat channel')
    centered = (signal - np.median(signal, axis=0)) / config['amplitude_scale_mV']
    result = np.zeros((12, wanted), dtype=np.float32)
    result[:, :len(signal)] = centered.T
    time_mask = np.zeros(wanted, dtype=bool)
    time_mask[:len(signal)] = True
    return result, time_mask
