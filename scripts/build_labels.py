"""Person B step 2: A's manifest -> frozen label map + per-record labels + label audit.

Run from the repository root:
    python -m scripts.build_labels [--data-root "$ECG_DATA_ROOT"]

Inputs: manifests/data/dataset_manifest.csv.gz (A, hash-checked against
outputs/data/index_summary.json and the pin in configs/labels.json),
configs/labels.json, manifests/labels/reference/dx_mapping_*.csv.
Outputs: manifests/labels/{record_labels.csv.gz, label_map.json, label_support_raw.csv,
rhythm_cooccurrence.csv, label_audit.json}, manifests/qa/excluded_records.csv and,
only when a data root is given, manifests/qa/header_crosscheck.json.
Fails if a frozen label misses the support rule in any dataset, if the official
equivalences differ from the config, or if a reference file hash changed.
Test command: python -m pytest tests/test_labels.py
"""
import argparse
import os
from pathlib import Path

from src.data import labels as L


def build_labels(manifest=L.A_MANIFEST, index_summary=L.A_INDEX_SUMMARY, config=L.LABEL_CONFIG,
                 reference_dir=L.REFERENCE_DIR, labels_dir=L.LABELS_DIR, qa_dir=L.QA_DIR):
    spec = L.load_spec(config)
    manifest_sha = L.check_a_manifest(manifest, index_summary, spec['upstream']['a_manifest_gzip_sha256'])
    reference_dir = Path(reference_dir)
    for name, expected in spec['reference']['files'].items():
        actual = L.sha256_file(reference_dir / name)
        if actual != expected:
            raise ValueError(f'{name} hash {actual} != {expected} pinned in configs/labels.json')
    mapping = L.load_dx_mapping(reference_dir)
    L.check_equivalences(spec, mapping)

    a_manifest = L.read_a_manifest(manifest)
    record_labels, duplicates = L.build_record_labels(a_manifest, spec)
    columns = L.label_columns_from_spec(spec)

    counts = L.label_counts(record_labels, spec, included_only=True)
    minimum = spec['support_rule']['min_positives_per_dataset']
    failing = [(row['dataset'], column, row[column]) for _, row in counts.iterrows()
               for column in columns if row[column] < minimum]
    if failing:
        raise ValueError(f'Support rule (>= {minimum} per dataset) fails: {failing}')

    # NSR: harmonized rule vs raw code, so the decision's effect is documented.
    equivalences = spec['equivalent_codes']
    raw_nsr = {}
    for dataset in L.DATASETS:
        sub = record_labels[(record_labels['dataset'] == dataset) & (record_labels['training_eligible'] == '1')]
        raw_nsr[dataset] = dict(
            raw_code_426783006=int(sum('426783006' in L.code_set(r, equivalences) for r in sub['raw_diagnosis'])),
            harmonized=int(sub['y_NSR'].astype(int).sum()) if 'y_NSR' in sub else None,
            n_included=len(sub))

    labels_dir, qa_dir = Path(labels_dir), Path(qa_dir)
    L.write_table(record_labels, labels_dir / 'record_labels.csv.gz')
    L.write_table(L.label_support(record_labels, spec, mapping), labels_dir / 'label_support_raw.csv')
    L.write_table(L.rhythm_cooccurrence(record_labels, spec), labels_dir / 'rhythm_cooccurrence.csv')
    excluded = L.excluded_records(record_labels, duplicates)
    L.write_table(excluded, qa_dir / 'excluded_records.csv')

    support = {row['dataset']: {c: int(row[c]) for c in columns} | {'none_of_K': int(row['none_of_K']),
                                                                    'n_included': int(row['n'])}
               for _, row in counts.iterrows()}
    label_map = dict(
        version=spec['version'], frozen_at=spec['frozen_at'], K=len(spec['labels']),
        labels=[dict(index=i, abbrev=lab['abbrev'], column=f'y_{lab["abbrev"]}', name=lab['name'],
                     snomed_codes=lab['snomed_codes'], exclude_if_any=lab.get('exclude_if_any', []),
                     definition_rule=lab['definition_rule'])
                for i, lab in enumerate(spec['labels'])],
        equivalent_codes=spec['equivalent_codes'],
        masked_datasets={lab['abbrev']: [] for lab in spec['labels']},
        mask_columns=[],
        negatives='A record with none of the K labels is all-zero (a true negative), never missing.',
        support_rule=spec['support_rule'],
        support_included=support,
        upstream=dict(spec['upstream'], verified_manifest_gzip_sha256=manifest_sha),
        reference=spec['reference'],
        decided_by=spec['decided_by'])
    L.write_json(label_map, labels_dir / 'label_map.json')

    b_excluded = excluded[excluded['excluded_by'] == 'B']
    audit = dict(
        a_manifest_gzip_sha256=manifest_sha,
        rows_indexed=len(record_labels),
        rows_signal_eligible=int((record_labels['signal_eligible'] == '1').sum()),
        rows_included=int((record_labels['training_eligible'] == '1').sum()),
        exclusions=L.exclusion_counts(record_labels).to_dict('records'),
        b_duplicate_copies=dict(
            count=len(b_excluded),
            raw_diagnosis_conflicting_pairs=int((b_excluded['twin_raw_diagnosis_diff'] == '1').sum()),
            target_label_conflicting_pairs=int((b_excluded['twin_target_labels_diff'] == '1').sum())),
        codes_absent_from_mapping=L.unmapped_codes(record_labels, mapping),
        known_quirks=dict(
            S23074='ningbo/g13/S23074.hea names JS23074.mat; repaired by A (signal file read from header), '
                   'kept as (Ningbo, S23074), never aliased to JS23074',
            JS13118='A: signal_eligible=0, header_checksum_mismatch; also fails PhysioNet SHA256SUMS.txt; '
                    'evidence outputs/data/integrity_exclusions.json',
            ptbxl_units='PTB-XL headers write unit "mv"; A reads units case-insensitively'),
        nsr_definition=dict(rule=spec['labels'][0]['definition_rule'], counts=raw_nsr),
        label_counts_included=counts.to_dict('records'),
        label_counts_indexed=L.label_counts(record_labels, spec, included_only=False).to_dict('records'))
    L.write_json(audit, labels_dir / 'label_audit.json')
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', type=Path, default=os.environ.get('ECG_DATA_ROOT'),
                        help='Challenge training/ directory; enables the header Dx cross-check (default $ECG_DATA_ROOT)')
    args = parser.parse_args()
    audit = build_labels()
    print(f'record_labels: {audit["rows_indexed"]} rows, {audit["rows_included"]} included')
    if args.data_root:
        result = L.header_crosscheck(L.read_a_manifest(), args.data_root)
        L.write_json(result, L.QA_DIR / 'header_crosscheck.json')
        print(f'header cross-check: {result["records_checked"]} headers, '
              f'{len(result["dx_mismatches"])} Dx mismatches, {len(result["missing_headers"])} missing')
        if result['dx_mismatches'] or result['missing_headers']:
            raise SystemExit('header cross-check failed; see manifests/qa/header_crosscheck.json')


if __name__ == '__main__':
    main()
