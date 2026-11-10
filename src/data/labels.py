"""Person B: label audit, record exclusions and the frozen per-record label table.

Inputs
    - Person A's ingestion manifest ``manifests/data/dataset_manifest.csv.gz``
      (77,333 rows; read-only, never modified here).
    - ``configs/labels.json``: frozen label definitions, SNOMED equivalences,
      support rule, split settings and the pinned upstream manifest hash.
    - Official Challenge 2021 mapping files in ``manifests/labels/reference/``.

Outputs (written by ``scripts/build_labels.py``)
    ``manifests/labels/record_labels.csv.gz`` (one row per A row),
    ``label_map.json``, ``label_support_raw.csv``, ``rhythm_cooccurrence.csv``,
    ``label_audit.json`` and ``manifests/qa/excluded_records.csv``.

Assumptions
    - A's ``signal_eligible`` / ``exclusion_reasons`` are adopted verbatim; B never
      re-admits or re-decides an A exclusion.
    - B's only exclusion: the Ningbo copy of every exact (``physical_sha256``)
      Chapman-Shaoxing/Ningbo duplicate. Any other cross-dataset duplicate is a
      new situation and raises instead of being silently decided.
    - Equivalent SNOMED codes are merged before labels are evaluated.
    - A record with none of the K labels is an all-zero (negative) row, not missing.

Test command: ``python -m pytest tests/test_labels.py``
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
A_MANIFEST = REPO / 'manifests/data/dataset_manifest.csv.gz'
A_INDEX_SUMMARY = REPO / 'outputs/data/index_summary.json'
LABEL_CONFIG = REPO / 'configs/labels.json'
REFERENCE_DIR = REPO / 'manifests/labels/reference'
LABELS_DIR = REPO / 'manifests/labels'
QA_DIR = REPO / 'manifests/qa'

# A's exact dataset strings, in the order used for every B table.
DATASETS = ['PTB-XL', 'Georgia', 'Chapman-Shaoxing', 'Ningbo']
B_DUPLICATE_REASON = 'duplicate_of_chapman_shaoxing'

# Columns copied from A's manifest into B's per-record outputs (A's names).
A_COLUMNS = ['dataset', 'record_id', 'relative_header', 'patient_id', 'patient_identity_status',
             'raw_diagnosis', 'signal_eligible', 'physical_sha256']
RECORD_LABEL_COLUMNS = ['dataset', 'record_id', 'record_key', 'relative_header', 'patient_id',
                        'patient_identity_status', 'raw_diagnosis', 'signal_eligible',
                        'physical_sha256', 'training_eligible', 'exclusion_reasons']


# --------------------------------------------------------------------------- io
def load_spec(path=None) -> dict:
    return json.loads(Path(path or LABEL_CONFIG).read_text())


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_table(path) -> pd.DataFrame:
    """Read CSV/CSV.gz as strings; empty cells stay '' (never NaN)."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    return frame.astype(object)


def write_table(frame: pd.DataFrame, path) -> None:
    """Write CSV deterministically; ``.gz`` output has a fixed gzip header (mtime=0)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = frame.to_csv(index=False, lineterminator='\n', quoting=csv.QUOTE_MINIMAL)
    data = text.encode('utf-8')
    if path.suffix == '.gz':
        buffer = io.BytesIO()
        with gzip.GzipFile(filename='', mode='wb', fileobj=buffer, mtime=0, compresslevel=9) as gz:
            gz.write(data)
        data = buffer.getvalue()
    path.write_bytes(data)


def write_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False) + '\n')


def read_a_manifest(path=None) -> pd.DataFrame:
    frame = read_table(path or A_MANIFEST)
    missing = set(A_COLUMNS + ['exclusion_reasons']) - set(frame.columns)
    if missing:
        raise ValueError(f'A manifest is missing columns: {sorted(missing)}')
    if frame.duplicated(['dataset', 'record_id']).any():
        raise ValueError('A manifest has duplicate (dataset, record_id) keys')
    unknown = set(frame['dataset']) - set(DATASETS)
    if unknown:
        raise ValueError(f'Unexpected dataset strings in A manifest: {sorted(unknown)}')
    return frame


def check_a_manifest(path, summary_path, pinned_sha256: str | None) -> str:
    """Fail unless the manifest on disk matches A's index summary and B's pin."""
    actual = sha256_file(path)
    summary = json.loads(Path(summary_path).read_text())
    if actual != summary['manifest_gzip_sha256']:
        raise ValueError(f'A manifest hash {actual} != index_summary.json '
                         f'{summary["manifest_gzip_sha256"]}; ask A before rebuilding')
    if pinned_sha256 and actual != pinned_sha256:
        raise ValueError(f'A manifest hash {actual} != pinned {pinned_sha256} in configs/labels.json; '
                         'A changed the manifest: review the change, update the pin and bump the version')
    return actual


# ------------------------------------------------------------------ dx parsing
def parse_dx(header_text: str) -> list[str]:
    """SNOMED codes from a WFDB header's ``# Dx:`` comment (cross-check only)."""
    for line in header_text.splitlines():
        line = line.strip()
        if not line.startswith('#'):
            continue
        body = line.lstrip('#').strip()
        if ':' in body and body.split(':', 1)[0].strip().lower() == 'dx':
            return [code.strip() for code in body.split(':', 1)[1].split(',') if code.strip()]
    return []


def code_set(raw_diagnosis: str, equivalences: dict[str, str]) -> frozenset:
    """Comma-separated raw codes -> set with equivalent codes merged."""
    codes = (code.strip() for code in str(raw_diagnosis).split(','))
    return frozenset(equivalences.get(code, code) for code in codes if code)


def load_dx_mapping(reference_dir=None) -> pd.DataFrame:
    """Official Challenge mapping: one row per SNOMED code with name/abbrev/scored."""
    reference_dir = Path(reference_dir or REFERENCE_DIR)
    parts = []
    for name, scored in [('dx_mapping_scored.csv', True), ('dx_mapping_unscored.csv', False)]:
        table = read_table(reference_dir / name)
        parts.append(pd.DataFrame({'snomed_code': table['SNOMEDCTCode'], 'dx_name': table['Dx'],
                                   'abbreviation': table['Abbreviation'], 'scored': scored,
                                   'notes': table.get('Notes', '')}))
    mapping = pd.concat(parts, ignore_index=True)
    if mapping['snomed_code'].duplicated().any():
        raise ValueError('A SNOMED code appears twice in the mapping files')
    return mapping


def equivalences_in_mapping(mapping: pd.DataFrame) -> set[frozenset]:
    """Pairs stated as 'We score X and Y as the same diagnosis' in the Notes column."""
    pairs = set()
    for note in mapping['notes']:
        match = re.search(r'score (\d+) and (\d+) as the same', str(note))
        if match:
            pairs.add(frozenset(match.groups()))
    return pairs


def check_equivalences(spec: dict, mapping: pd.DataFrame) -> None:
    configured = {frozenset(pair) for pair in spec['equivalent_codes'].items()}
    official = equivalences_in_mapping(mapping)
    if configured != official:
        raise ValueError(f'configs/labels.json equivalences {configured} != official mapping {official}')


# ----------------------------------------------------------------- exclusions
def find_cross_dataset_duplicates(frame: pd.DataFrame) -> pd.DataFrame:
    """Exact duplicates (same physical_sha256) across datasets among A-eligible rows.

    Returns one row per Ningbo copy: ``record_id`` (Ningbo), ``twin_record_id``
    (Chapman-Shaoxing) and both raw diagnoses. Raises for any other dataset pairing.
    """
    eligible = frame[(frame['signal_eligible'] == '1') & (frame['physical_sha256'] != '')]
    datasets_per_hash = eligible.groupby('physical_sha256')['dataset'].nunique()
    shared = datasets_per_hash[datasets_per_hash > 1].index
    cross = eligible[eligible['physical_sha256'].isin(shared)]
    rows = []
    for sha, group in cross.groupby('physical_sha256', sort=True):
        if set(group['dataset']) != {'Chapman-Shaoxing', 'Ningbo'}:
            raise ValueError(f'Unhandled cross-dataset duplicate {sha}: {sorted(set(group["dataset"]))}')
        chapman = group[group['dataset'] == 'Chapman-Shaoxing'].sort_values('record_id')
        twin = chapman.iloc[0]
        for _, copy in group[group['dataset'] == 'Ningbo'].iterrows():
            rows.append(dict(dataset='Ningbo', record_id=copy['record_id'],
                             raw_diagnosis=copy['raw_diagnosis'], twin_dataset='Chapman-Shaoxing',
                             twin_record_id=twin['record_id'], twin_raw_diagnosis=twin['raw_diagnosis'],
                             physical_sha256=sha))
    columns = ['dataset', 'record_id', 'raw_diagnosis', 'twin_dataset', 'twin_record_id',
               'twin_raw_diagnosis', 'physical_sha256']
    return pd.DataFrame(rows, columns=columns).sort_values('record_id', ignore_index=True)


def apply_exclusions(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add ``training_eligible`` and B's reasons (appended to A's with '|')."""
    out = frame.copy()
    duplicates = find_cross_dataset_duplicates(out)
    b_reason = {('Ningbo', rid): f'{B_DUPLICATE_REASON}:{twin}'
                for rid, twin in zip(duplicates['record_id'], duplicates['twin_record_id'])}
    reasons, eligible = [], []
    for dataset, record_id, a_ok, a_reasons in zip(out['dataset'], out['record_id'],
                                                   out['signal_eligible'], out['exclusion_reasons']):
        parts = [part for part in a_reasons.split('|') if part]
        extra = b_reason.get((dataset, record_id))
        if extra:
            parts.append(extra)
        reasons.append('|'.join(parts))
        eligible.append('1' if a_ok == '1' and not extra else '0')
    out['exclusion_reasons'] = reasons
    out['training_eligible'] = eligible
    return out, duplicates


# --------------------------------------------------------------------- labels
def label_columns_from_spec(spec: dict) -> list[str]:
    return [f'y_{label["abbrev"]}' for label in spec['labels']]


def label_values(codes: frozenset, label: dict, equivalences: dict[str, str]) -> str:
    targets = {equivalences.get(c, c) for c in label['snomed_codes']}
    blockers = {equivalences.get(c, c) for c in label.get('exclude_if_any', [])}
    return '1' if (codes & targets) and not (codes & blockers) else '0'


def build_record_labels(a_manifest: pd.DataFrame, spec: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per A row with B eligibility, reasons and the K ``y_*`` columns."""
    frame, duplicates = apply_exclusions(a_manifest)
    frame['record_key'] = frame['dataset'] + '/' + frame['record_id']
    equivalences = spec['equivalent_codes']
    codes = [code_set(raw, equivalences) for raw in frame['raw_diagnosis']]
    for label, column in zip(spec['labels'], label_columns_from_spec(spec)):
        frame[column] = [label_values(c, label, equivalences) for c in codes]
    order = {name: i for i, name in enumerate(DATASETS)}
    frame = frame.assign(_order=frame['dataset'].map(order)).sort_values(
        ['_order', 'record_id'], kind='mergesort').drop(columns='_order')
    columns = RECORD_LABEL_COLUMNS + label_columns_from_spec(spec)
    return frame[columns].reset_index(drop=True), duplicates


# ---------------------------------------------------------------------- audit
def _codes_frame(frame: pd.DataFrame, equivalences: dict[str, str]) -> pd.Series:
    return frame['raw_diagnosis'].map(lambda raw: code_set(raw, equivalences))


def label_support(record_labels: pd.DataFrame, spec: dict, mapping: pd.DataFrame) -> pd.DataFrame:
    """Positives/prevalence per (merged) SNOMED code x dataset, indexed vs included."""
    equivalences = spec['equivalent_codes']
    merged_from: dict[str, list[str]] = {}
    for src, dst in equivalences.items():
        merged_from.setdefault(dst, [dst]).append(src)
    names = mapping.set_index('snomed_code')
    codes = _codes_frame(record_labels, equivalences)
    included = record_labels['training_eligible'] == '1'
    rows = []
    for dataset in DATASETS:
        in_ds = record_labels['dataset'] == dataset
        n_all, n_inc = int(in_ds.sum()), int((in_ds & included).sum())
        counts_all, counts_inc = {}, {}
        for code_list, inc in zip(codes[in_ds], included[in_ds]):
            for code in code_list:
                counts_all[code] = counts_all.get(code, 0) + 1
                if inc:
                    counts_inc[code] = counts_inc.get(code, 0) + 1
        for code in sorted(counts_all, key=lambda c: (-counts_inc.get(c, 0), c)):
            known = code in names.index
            rows.append(dict(
                dataset=dataset, snomed_code=code,
                abbreviation=names.loc[code, 'abbreviation'] if known else '',
                dx_name=names.loc[code, 'dx_name'] if known else '',
                in_mapping='scored' if known and names.loc[code, 'scored'] else ('unscored' if known else 'absent'),
                merged_codes='|'.join(sorted(merged_from.get(code, [code]))),
                positives_indexed=counts_all[code], n_indexed=n_all,
                prevalence_indexed=round(counts_all[code] / n_all, 6) if n_all else 0.0,
                positives_included=counts_inc.get(code, 0), n_included=n_inc,
                prevalence_included=round(counts_inc.get(code, 0) / n_inc, 6) if n_inc else 0.0))
    return pd.DataFrame(rows)


def rhythm_cooccurrence(record_labels: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Included set: per dataset, records carrying both rhythm code A and B."""
    codes = _codes_frame(record_labels, spec['equivalent_codes'])
    rhythm = spec['rhythm_codes_for_audit']
    included = record_labels['training_eligible'] == '1'
    rows = []
    for dataset in DATASETS:
        mask = included & (record_labels['dataset'] == dataset)
        sub = codes[mask]
        for first, first_code in rhythm.items():
            row = dict(dataset=dataset, rhythm=first, n_included=int(mask.sum()))
            for second, second_code in rhythm.items():
                row[second] = int(sum(1 for c in sub if first_code in c and second_code in c))
            rows.append(row)
    return pd.DataFrame(rows)


def label_counts(record_labels: pd.DataFrame, spec: dict, included_only=True) -> pd.DataFrame:
    """Per dataset x frozen label positives (and none-of-K count)."""
    columns = label_columns_from_spec(spec)
    frame = record_labels[record_labels['training_eligible'] == '1'] if included_only else record_labels
    rows = []
    for dataset in DATASETS:
        sub = frame[frame['dataset'] == dataset]
        values = sub[columns].astype(int)
        row = dict(dataset=dataset, n=len(sub))
        for column in columns:
            row[column] = int(values[column].sum())
        row['none_of_K'] = int((values.sum(axis=1) == 0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def unmapped_codes(record_labels: pd.DataFrame, mapping: pd.DataFrame) -> dict[str, list[str]]:
    known = set(mapping['snomed_code'])
    out = {}
    for dataset in DATASETS:
        raw = record_labels.loc[record_labels['dataset'] == dataset, 'raw_diagnosis']
        found = {c.strip() for text in raw for c in text.split(',') if c.strip()} - known
        out[dataset] = sorted(found)
    return out


def exclusion_counts(record_labels: pd.DataFrame) -> pd.DataFrame:
    """Per dataset: indexed, A exclusions by reason, B exclusions, included."""
    rows = []
    for dataset in DATASETS:
        sub = record_labels[record_labels['dataset'] == dataset]
        a_excluded = sub[sub['signal_eligible'] != '1']
        b_excluded = sub[(sub['signal_eligible'] == '1') & (sub['training_eligible'] != '1')]
        row = dict(dataset=dataset, indexed=len(sub), a_excluded=len(a_excluded))
        for reason in ['flat_lead', 'nonfinite_signal', 'severe_adc_saturation', 'header_checksum_mismatch']:
            row[f'a_{reason}'] = int(a_excluded['exclusion_reasons'].map(
                lambda text: reason in text.split('|')).sum())
        other = {r for text in a_excluded['exclusion_reasons'] for r in text.split('|') if r} - {
            'flat_lead', 'nonfinite_signal', 'severe_adc_saturation', 'header_checksum_mismatch'}
        row['a_other_reasons'] = '|'.join(sorted(other))
        row['b_duplicate_of_chapman_shaoxing'] = len(b_excluded)
        row['included'] = int((sub['training_eligible'] == '1').sum())
        row['has_patient_id'] = int(((sub['training_eligible'] == '1') & (sub['patient_id'] != '')).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def excluded_records(record_labels: pd.DataFrame, duplicates: pd.DataFrame) -> pd.DataFrame:
    """Every excluded row, separating raw-Dx disagreement from target-label disagreement."""
    excluded = record_labels[record_labels['training_eligible'] != '1'].copy()
    excluded['excluded_by'] = ['A' if ok != '1' else 'B' for ok in excluded['signal_eligible']]
    twins = duplicates.set_index('record_id')
    target_columns = [column for column in record_labels.columns if column.startswith('y_')]
    keyed = record_labels.set_index(['dataset', 'record_id'])

    excluded['twin_record_key'] = [
        f'Chapman-Shaoxing/{twins.loc[rid, "twin_record_id"]}' if by == 'B' else ''
        for rid, by in zip(excluded['record_id'], excluded['excluded_by'])]
    excluded['twin_raw_diagnosis'] = [
        twins.loc[rid, 'twin_raw_diagnosis'] if by == 'B' else ''
        for rid, by in zip(excluded['record_id'], excluded['excluded_by'])]
    excluded['twin_raw_diagnosis_diff'] = [
        ('1' if code_set(raw, {}) != code_set(twin, {}) else '0') if by == 'B' else ''
        for raw, twin, by in zip(excluded['raw_diagnosis'], excluded['twin_raw_diagnosis'],
                                 excluded['excluded_by'])]

    target_differences = []
    for record_id, by in zip(excluded['record_id'], excluded['excluded_by']):
        if by != 'B':
            target_differences.append('')
            continue
        twin_id = twins.loc[record_id, 'twin_record_id']
        current = keyed.loc[('Ningbo', record_id), target_columns].tolist()
        twin = keyed.loc[('Chapman-Shaoxing', twin_id), target_columns].tolist()
        target_differences.append('1' if current != twin else '0')
    excluded['twin_target_labels_diff'] = target_differences

    columns = ['dataset', 'record_id', 'excluded_by', 'exclusion_reasons', 'raw_diagnosis',
               'twin_record_key', 'twin_raw_diagnosis', 'twin_raw_diagnosis_diff',
               'twin_target_labels_diff']
    return excluded[columns].reset_index(drop=True)


def header_crosscheck(a_manifest: pd.DataFrame, data_root) -> dict:
    """Compare every header's Dx with A's raw_diagnosis (as sets). Expected: 0 mismatches."""
    root = Path(data_root)
    mismatches, missing = [], []
    for dataset, record_id, rel, raw in zip(a_manifest['dataset'], a_manifest['record_id'],
                                            a_manifest['relative_header'], a_manifest['raw_diagnosis']):
        path = root / rel
        if not path.is_file():
            missing.append(f'{dataset}/{record_id}')
            continue
        header_codes = set(parse_dx(path.read_text(errors='replace')))
        if header_codes != set(code_set(raw, {})):
            mismatches.append(f'{dataset}/{record_id}')
    return dict(records_checked=len(a_manifest) - len(missing), missing_headers=missing,
                dx_mismatches=mismatches)
