"""Index four raw Challenge cohorts using WFDB headers; no absolute paths saved."""
import argparse
from collections import Counter
from pathlib import Path

import wfdb

from src.data.preparation_io import DATASETS, portable_error, unique_rows, write_csv, write_json


FIELDS = ['dataset', 'record_id', 'relative_header', 'header_ok', 'error', 'fs',
          'n_samples', 'n_leads', 'duration_sec', 'leads', 'dx_raw', 'age_raw',
          'sex_raw', 'patient_id_raw', 'signal_files', 'signal_units']


def index_data(data_root, work_dir):
    root, work = Path(data_root).expanduser().resolve(), Path(work_dir)
    rows = []
    for dataset, folder in DATASETS.items():
        if not (root / folder).is_dir():
            raise ValueError(f'Missing raw dataset folder: {folder}')
        headers = sorted((root / folder).rglob('*.hea'))
        if not headers:
            raise ValueError(f'No headers found for {dataset}')
        for path in headers:
            row = dict.fromkeys(FIELDS, '')
            row.update(dataset=dataset, record_id=path.stem,
                       relative_header=path.relative_to(root).as_posix(), header_ok='False')
            try:
                if not path.resolve().is_relative_to(root):
                    raise ValueError('Header resolves outside the raw-data root')
                header = wfdb.rdheader(str(path.with_suffix('')))
                comments = {}
                for comment in header.comments or []:
                    if ':' in comment:
                        name, value = comment.split(':', 1)
                        comments[name.strip().lower()] = value.strip()
                row.update(header_ok='True', fs=header.fs, n_samples=header.sig_len,
                           n_leads=header.n_sig, duration_sec=header.sig_len / header.fs,
                           leads='|'.join(header.sig_name), dx_raw=comments.get('dx', ''),
                           age_raw=comments.get('age', ''), sex_raw=comments.get('sex', ''),
                           patient_id_raw=comments.get('patientid', comments.get('patient_id', '')),
                           signal_files='|'.join(header.file_name), signal_units='|'.join(header.units))
            except Exception as exc:
                row['error'] = portable_error(exc, root)
            rows.append(row)
        print(f'Indexed {dataset}: {len(headers)} headers', flush=True)
    unique_rows(rows, 'header index')
    write_csv(work / 'ecg_metadata_all.csv', rows, FIELDS)
    write_json(work / 'header_index_summary.json', dict(
        records=len(rows), by_dataset=dict(Counter(row['dataset'] for row in rows)),
        header_errors=sum(row['header_ok'] != 'True' for row in rows),
        paths='relative_header and signal filenames are relative to the raw training directory'))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--work-dir', required=True, type=Path)
    args = parser.parse_args()
    index_data(args.data_root, args.work_dir)


if __name__ == '__main__':
    main()
