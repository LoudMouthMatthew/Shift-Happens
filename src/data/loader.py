"""Person A: explicit-root ECG loading and batches; see src/data/README.md.

Callers supply Person B's selected rows and optional label columns. No diagnosis
mapping, split creation, duplicate decisions or reduced-lead masking here.
"""
import csv
import gzip
import numpy as np
import torch
from torch.utils.data import Dataset
from .preprocessing import LEADS, canonical_record, load_config, physical_sha256, preprocess


def read_manifest(path):
    """Read CSV or CSV.gz without changing eligibility or split membership."""
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


class ECGDataset(Dataset):
    def __init__(self, rows, data_root, config=None, label_columns=None, label_mask_columns=None,
                 verify_waveform_hash=True):
        self.rows = [dict(row) for row in rows]
        self.data_root = data_root
        self.config = load_config() if config is None else config
        self.label_columns = list(label_columns or [])
        self.label_mask_columns = list(label_mask_columns or [])
        if not isinstance(verify_waveform_hash, bool):
            raise TypeError('verify_waveform_hash must be bool')
        self.verify_waveform_hash = verify_waveform_hash
        if self.label_mask_columns and len(self.label_mask_columns) != len(self.label_columns):
            raise ValueError('Provide one mask column per label column')
        for row in self.rows:
            if str(row.get('signal_eligible', '')) != '1':
                raise ValueError(f'Record is not signal-eligible: {row.get("record_id")}')
            if 'training_eligible' in row and str(row['training_eligible']) != '1':
                raise ValueError('Caller supplied a training-ineligible record')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        rec, signal = canonical_record(row['relative_header'], self.data_root)
        if self.verify_waveform_hash and row.get('physical_sha256') and physical_sha256(signal, rec.fs) != row['physical_sha256']:
            raise ValueError(f'Waveform changed since audit: {row["record_id"]}')
        for field, actual in [('sample_rate_hz', rec.fs), ('n_samples', rec.sig_len), ('duration_seconds', rec.sig_len / rec.fs)]:
            if row.get(field) and not np.isclose(float(row[field]), actual, rtol=0, atol=1e-9):
                raise ValueError(f'Header/manifest mismatch: {field}')
        if row.get('lead_names') and row['lead_names'].split('|') != list(rec.sig_name):
            raise ValueError('Header/manifest lead mismatch')
        raw_dx = ''
        for comment in rec.comments or []:
            if ':' in comment and comment.split(':', 1)[0].strip().lower() == 'dx':
                raw_dx = comment.split(':', 1)[1].strip()
        if 'raw_diagnosis' in row:
            def codes(text):
                return {value.strip() for value in text.split(',') if value.strip()}
            if codes(raw_dx) != codes(row['raw_diagnosis']):
                raise ValueError('Header/manifest raw diagnosis mismatch')
        waveform, time_mask = preprocess(signal, float(rec.fs), self.config)
        metadata = dict(record_id=row['record_id'], dataset_id=row['dataset'],
                        relative_header=row['relative_header'], sample_rate_hz=float(rec.fs),
                        duration_seconds=rec.sig_len / rec.fs, n_samples=rec.sig_len,
                        lead_names=list(LEADS), source_lead_names=list(rec.sig_name),
                        patient_id=row.get('patient_id', row.get('patient_group', '')),
                        patient_identity_status=row.get('patient_identity_status', 'unknown'),
                        raw_diagnosis=raw_dx, signal_eligible=True,
                        validation_status=row.get('validation_status', 'signal_eligible'),
                        quality_flags=row.get('quality_flags', ''))
        item = dict(waveform=torch.from_numpy(waveform), time_mask=torch.from_numpy(time_mask),
                    record_key=f'{row["dataset"]}/{row["record_id"]}', metadata=metadata)
        if self.label_columns:
            labels = np.array([float(row[name]) if str(row[name]).strip() else np.nan for name in self.label_columns], dtype=np.float32)
            masks = (np.array([float(row[name]) for name in self.label_mask_columns], dtype=np.float32)
                     if self.label_mask_columns else np.ones_like(labels))
            if not np.isin(masks, [0, 1]).all() or not np.isin(labels[masks == 1], [0, 1]).all():
                raise ValueError('Known labels and masks must be binary')
            item.update(labels=torch.from_numpy(labels), label_mask=torch.from_numpy(masks))
        return item


def collate_ecg(items):
    """Stack tensors, retaining metadata and IDs in exactly the same row order."""
    if not items:
        raise ValueError('Cannot collate an empty batch')
    labeled = ['labels' in item for item in items]
    if any(labeled) and not all(labeled):
        raise ValueError('Mixed labeled/unlabeled batch')
    batch = dict(waveform=torch.stack([item['waveform'] for item in items]),
                 time_mask=torch.stack([item['time_mask'] for item in items]),
                 record_key=[item['record_key'] for item in items],
                 metadata=[item['metadata'] for item in items])
    if all(labeled):
        batch['labels'] = torch.stack([item['labels'] for item in items])
        batch['label_mask'] = torch.stack([item['label_mask'] for item in items])
    return batch
