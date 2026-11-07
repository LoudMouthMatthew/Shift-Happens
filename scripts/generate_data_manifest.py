"""Export Person A's manifest from regenerated metadata, quality and patient CSVs."""
import argparse
from datetime import date
import hashlib
from pathlib import Path

from src.data.preparation_io import (csv_bytes, gzip_bytes, read_csv, relative_path,
                                     sha256_file, unique_rows, write_bytes, write_json)


FIELDS = ['dataset', 'record_id', 'relative_header', 'sample_rate_hz', 'n_samples',
          'duration_seconds', 'lead_names', 'raw_diagnosis', 'patient_id',
          'patient_identity_status', 'signal_eligible', 'validation_status',
          'exclusion_reasons', 'quality_flags', 'physical_sha256']


def generate_data_manifest(metadata, quality, patients, output, summary, snapshot_date=None):
    inputs = [Path(path) for path in (metadata, quality, patients)]
    output, summary = Path(output), Path(summary)
    if len({output.resolve(), summary.resolve()}) != 2:
        raise ValueError('Manifest and summary must be distinct files')
    if {output.resolve(), summary.resolve()} & {path.resolve() for path in inputs}:
        raise ValueError('Output cannot overwrite an input')
    if output.exists() or summary.exists():
        raise FileExistsError('Choose new manifest/summary paths; existing outputs are never overwritten')
    if not output.name.endswith('.csv.gz'):
        raise ValueError('Manifest output must end in .csv.gz')
    snapshot_date = snapshot_date or date.today().isoformat()
    date.fromisoformat(snapshot_date)
    digests = [sha256_file(path) for path in inputs]
    metadata_rows, quality_rows, patient_rows = [read_csv(path) for path in inputs]
    if not metadata_rows:
        raise ValueError('Empty metadata index')
    meta = unique_rows(metadata_rows, 'metadata')
    qs = unique_rows(quality_rows, 'quality')
    ps = unique_rows(patient_rows, 'patients')
    if set(meta) != set(qs) or set(meta) != set(ps):
        raise ValueError('Metadata/quality/patient key coverage differs; no records may be silently dropped')
    rows = []
    for row in metadata_rows:
        identifier = row['dataset'], row['record_id']
        q, p = qs[identifier], ps[identifier]
        relative_path(row['relative_header'])
        if row['relative_header'] != q['relative_header']:
            raise ValueError('Metadata/quality source paths disagree')
        if q['signal_eligible'] not in ('0', '1'):
            raise ValueError('Invalid signal eligibility value')
        if (q['signal_eligible'] == '1') == bool(q['exclusion_reasons']):
            raise ValueError('Signal eligibility and exclusion reasons disagree')
        rows.append(dict(dataset=row['dataset'], record_id=row['record_id'],
            relative_header=row['relative_header'], sample_rate_hz=row['fs'],
            n_samples=row['n_samples'], duration_seconds=row['duration_sec'],
            lead_names=row['leads'], raw_diagnosis=row['dx_raw'],
            patient_id=p['patient_group'], patient_identity_status=p['patient_identity_status'],
            signal_eligible=q['signal_eligible'],
            validation_status='signal_eligible' if q['signal_eligible'] == '1' else 'signal_excluded',
            exclusion_reasons=q['exclusion_reasons'], quality_flags=q['quality_flags'],
            physical_sha256=q['physical_sha256']))
    if digests != [sha256_file(path) for path in inputs]:
        raise ValueError('An upstream input changed while generating the manifest')
    raw = csv_bytes(rows, FIELDS)
    compressed = gzip_bytes(raw)
    report = dict(snapshot_date=snapshot_date,
        scope='Person A: signal indexing and ingestion only; not a training cohort or split assignment',
        records=len(rows), signal_eligible=sum(r['signal_eligible'] == '1' for r in rows),
        datasets={d: dict(records=sum(r['dataset'] == d for r in rows),
            signal_eligible=sum(r['dataset'] == d and r['signal_eligible'] == '1' for r in rows))
            for d in sorted({r['dataset'] for r in rows})},
        manifest_uncompressed_sha256=hashlib.sha256(raw).hexdigest(),
        manifest_gzip_sha256=hashlib.sha256(compressed).hexdigest(),
        source_artifacts={role: dict(filename=path.name, sha256=digest)
            for role, path, digest in zip(('metadata', 'quality', 'patients'), inputs, digests)},
        patient_id_provenance='Original PTB-XL patient IDs recovered after demographic and 24 waveform checks; other identities remain unknown where absent.',
        labels='Raw codes only; no target mapping, label negatives or split membership.',
        integrity_policy='Audit excludes header checksum mismatches, including Ningbo/JS13118; no hard-coded record blacklist.')
    write_bytes(output, compressed)
    write_json(summary, report)
    print(f'Generated {len(rows)} manifest rows; {report["signal_eligible"]} signal-eligible', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', required=True, type=Path)
    parser.add_argument('--quality', required=True, type=Path)
    parser.add_argument('--patients', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--summary', required=True, type=Path)
    parser.add_argument('--snapshot-date')
    args = parser.parse_args()
    generate_data_manifest(args.metadata, args.quality, args.patients,
                           args.output, args.summary, args.snapshot_date)


if __name__ == '__main__':
    main()
