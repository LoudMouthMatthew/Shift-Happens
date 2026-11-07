"""Portable CSV/JSON helpers for Person A's offline preparation outputs."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path, PureWindowsPath


DATASETS = {'PTB-XL': 'ptb-xl', 'Georgia': 'georgia',
            'Chapman-Shaoxing': 'chapman_shaoxing', 'Ningbo': 'ningbo'}


def key(row):
    return row['dataset'], row['record_id']


def read_csv(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def unique_rows(rows, name):
    result = {}
    for row in rows:
        identifier = key(row)
        if any(not v or v != v.strip() for v in identifier):
            raise ValueError(f'{name}: invalid record key')
        if identifier in result:
            raise ValueError(f'{name}: duplicate record key {identifier}')
        result[identifier] = row
    return result


def sha256_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def relative_path(value):
    path = Path(value)
    if not value or path.is_absolute() or PureWindowsPath(value).drive or '\\' in value or '..' in path.parts:
        raise ValueError('Expected a relative path inside the dataset/cache root')
    return path


def portable_error(error, data_root):
    return f'{type(error).__name__}: {error}'.replace(str(Path(data_root).resolve()), '<data-root>')


def csv_bytes(rows, fields=None):
    rows = list(rows)
    if fields is None:
        if not rows:
            raise ValueError('Explicit columns required for an empty CSV')
        fields = list(rows[0])
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def gzip_bytes(raw):
    target = io.BytesIO()
    with gzip.GzipFile(filename='', mode='wb', fileobj=target, compresslevel=9, mtime=0) as stream:
        stream.write(raw)
    return target.getvalue()


def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(data)


def write_csv(path, rows, fields=None):
    raw = csv_bytes(rows, fields)
    write_bytes(path, gzip_bytes(raw) if str(path).endswith('.gz') else raw)


def write_json(path, value):
    write_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + '\n').encode())
