"""Fixed 120-feature ECG summary; no learned preprocessing or clinical intervals.

Input is A's canonical [12,T] waveform and contiguous valid-time prefix. Padding
never contributes. Ten features per lead, flattened in canonical lead order.
No dataset IDs, diagnosis fields or record-length features enter the predictor.
"""
from __future__ import annotations

import numpy as np

LEAD_NAMES = ('I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6')
STAT_NAMES = ('std', 'rms', 'iqr', 'p05', 'p95', 'mean_abs_diff',
              'zero_crossing_rate', 'power_0p5_5', 'power_5_15', 'power_15_40')
FEATURE_VERSION = 'waveform-summary-v1.1'


def feature_names():
    return [f'{lead}/{stat}' for lead in LEAD_NAMES for stat in STAT_NAMES]


def as_numpy(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def extract_features(waveform, time_mask, *, sample_rate_hz=500):
    """Return finite float32 [120], with fixed bands and no peak/RR inference.

    Spectral features are Hann-windowed, mean-removed squared rFFT magnitudes.
    Each band is divided by total positive-frequency power up to Nyquist.
    Both +0.0 and -0.0 are treated as nonnegative for zero crossings.
    Zero-energy channels have zero relative power. Such channels are expected
    when applying E's official reduced-lead masks (A rejects raw flat channels).
    """
    x = np.asarray(as_numpy(waveform), dtype=np.float64)
    mask = as_numpy(time_mask)
    if x.ndim != 2 or x.shape[0] != 12 or mask.shape != (x.shape[1],):
        raise ValueError('Expected waveform [12,T] and time_mask [T]')
    if not np.isin(mask, [0, 1]).all():
        raise ValueError('time_mask must be binary')
    n = int(mask.sum())
    if n < 4 or not np.array_equal(mask.astype(bool), np.arange(len(mask)) < n):
        raise ValueError('Need at least four samples in a contiguous valid prefix')
    if not np.isfinite(x).all():
        raise ValueError('Waveform contains nonfinite samples')
    if not np.isfinite(sample_rate_hz) or sample_rate_hz < 80:
        raise ValueError('Sampling rate must be finite and >=80 Hz for fixed bands')
    x = x[:, :n]
    q05, q25, q75, q95 = np.percentile(x, [5, 25, 75, 95], axis=1)
    spectrum = np.abs(np.fft.rfft((x-x.mean(axis=1, keepdims=True))*np.hanning(n), axis=1))**2
    frequencies = np.fft.rfftfreq(n, d=1/float(sample_rate_hz))
    total = spectrum[:, frequencies > 0].sum(axis=1)
    relative = []
    for low, high in ((.5, 5), (5, 15), (15, 40)):
        band = (frequencies >= low) & ((frequencies <= high) if high == 40 else (frequencies < high))
        power = spectrum[:, band].sum(axis=1)
        relative.append(np.divide(power, total, out=np.zeros_like(total), where=total > 0))
    stats = [x.std(axis=1), np.sqrt(np.mean(x*x, axis=1)), q75-q25, q05, q95,
             np.mean(np.abs(np.diff(x, axis=1)), axis=1),
             np.mean((x[:, 1:] < 0) != (x[:, :-1] < 0), axis=1), *relative]
    with np.errstate(over='ignore', invalid='ignore'):
        features = np.stack(stats, axis=1).reshape(-1).astype(np.float32)
    if features.shape != (len(feature_names()),) or not np.isfinite(features).all():
        raise ValueError('Nonfinite or invalid extracted features')
    return features
