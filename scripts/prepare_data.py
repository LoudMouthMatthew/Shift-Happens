"""One command: raw Challenge ECGs -> index -> audit -> patients -> manifest.

Run from repository root. Existing work directories must be empty; raw files
and the tracked manifest are never overwritten. PTB-XL downloads are opt-in.
"""
import argparse
import gzip
import hashlib
from pathlib import Path

from scripts.index_data import index_data
from scripts.audit_data import audit_data
from scripts.recover_patient_metadata import recover_patient_metadata
from scripts.generate_data_manifest import generate_data_manifest
from src.data.preparation_io import write_json


def prepare_data(data_root, work_dir, workers=4, source_cache=None, download=False,
                 snapshot_date=None, verify_against=None):
    work = Path(work_dir)
    if work.exists() and any(work.iterdir()):
        raise FileExistsError('Use a new or empty work directory to preserve previous preparation outputs')
    if workers < 1:
        raise ValueError('workers must be positive')
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError('Raw training directory does not exist')
    if work.resolve().is_relative_to(root):
        raise ValueError('Work directory must be outside the raw training directory')
    work.mkdir(parents=True, exist_ok=True)
    index_data(root, work)
    audit_data(root, work, workers)
    recover_patient_metadata(root, work, source_cache, download)
    report = generate_data_manifest(work / 'ecg_metadata_all.csv', work / 'signal_quality_all.csv',
        work / 'patient_groups.csv', work / 'dataset_manifest.csv.gz', work / 'index_summary.json', snapshot_date)
    if verify_against:
        expected = Path(verify_against).read_bytes()
        actual = (work / 'dataset_manifest.csv.gz').read_bytes()
        equal = gzip.decompress(actual) == gzip.decompress(expected)
        write_json(work / 'manifest_comparison.json', dict(
            uncompressed_bytes_identical=equal, gzip_bytes_identical=actual == expected,
            expected_uncompressed_sha256=hashlib.sha256(gzip.decompress(expected)).hexdigest(),
            rebuilt_uncompressed_sha256=report['manifest_uncompressed_sha256']))
        if not equal:
            raise ValueError('Rebuilt manifest differs from the reference; inspect outputs before using it')
        print('PASS: rebuilt CSV is byte-identical to the reference manifest', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--work-dir', required=True, type=Path)
    parser.add_argument('--workers', default=4, type=int)
    parser.add_argument('--source-cache', type=Path)
    parser.add_argument('--download', action='store_true', help='Fetch missing public PTB-XL reference files')
    parser.add_argument('--snapshot-date')
    parser.add_argument('--verify-against', type=Path)
    args = parser.parse_args()
    prepare_data(args.data_root, args.work_dir, args.workers, args.source_cache,
                 args.download, args.snapshot_date, args.verify_against)


if __name__ == '__main__':
    main()
