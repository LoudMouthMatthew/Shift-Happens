"""Person B step 4: QA checks on the frozen labels/splits -> manifests/qa/qa_summary.md.

Run from the repository root after scripts.build_labels and scripts.build_splits:
    python -m scripts.qa_splits [--data-root "$ECG_DATA_ROOT"] [--skip-rebuild]

`--skip-rebuild` is verification/read-only mode: check 9 is skipped and committed
QA artifacts are not rewritten. Run without it when intentionally regenerating QA outputs.

Checks (rationale in doc/B_process.md): 1 held-out isolation, 2 disjointness, 3 coverage, 4 group
integrity, 5 duplicates, 6 duplicate label conflicts (info), 7 label integrity,
8 evaluability, 9 determinism (two fresh rebuilds == committed files), 10 upstream
consistency with A, 11 loader smoke (needs raw data + torch), 12 smoke manifests,
13 split_meta freshness.
Writes manifests/qa/{qa_summary.md, qa_results.json, prior_shift.csv, split_counts.csv}.
Exit code 1 if any check FAILs. SKIP (no raw data / --skip-rebuild) is reported, not failed.
"""
import argparse
import json
import os
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

from src.data import labels as L
from src.data import splits as S

LABEL_OUTPUTS = ['record_labels.csv.gz', 'label_map.json', 'label_support_raw.csv',
                 'rhythm_cooccurrence.csv', 'label_audit.json']
QA_OUTPUTS = ['excluded_records.csv']


class QA:
    def __init__(self):
        self.results = []

    def add(self, number, name, status, detail):
        self.results.append(dict(check=number, name=name, status=status, detail=detail))
        print(f'[{status:4}] {number:>2} {name}: {detail}')

    @property
    def failed(self):
        return any(r['status'] == 'FAIL' for r in self.results)


def load_inputs(labels_dir, splits_dir):
    record_labels = L.read_table(Path(labels_dir) / 'record_labels.csv.gz')
    label_map = S.load_label_map(Path(labels_dir) / 'label_map.json')
    meta = json.loads((Path(splits_dir) / 'split_meta.json').read_text())
    rotations = {d: S.load_rotation(d, splits_dir=splits_dir) for d in L.DATASETS}
    smokes = {d: S.load_rotation(d, smoke=True, splits_dir=splits_dir) for d in L.DATASETS}
    return record_labels, label_map, meta, rotations, smokes


def rebuild(tmp: Path):
    from scripts.build_labels import build_labels
    from scripts.build_splits import build_splits
    build_labels(labels_dir=tmp / 'labels', qa_dir=tmp / 'qa')
    build_splits(labels_dir=tmp / 'labels', splits_dir=tmp / 'splits')
    hashes = {f'labels/{n}': L.sha256_file(tmp / 'labels' / n) for n in LABEL_OUTPUTS}
    hashes |= {f'qa/{n}': L.sha256_file(tmp / 'qa' / n) for n in QA_OUTPUTS}
    hashes |= {f'splits/{p.name}': L.sha256_file(p) for p in sorted((tmp / 'splits').iterdir())}
    return hashes


def run_checks(args):
    qa = QA()
    labels_dir, splits_dir, qa_dir = L.LABELS_DIR, S.SPLITS_DIR, L.QA_DIR
    record_labels, label_map, meta, rotations, smokes = load_inputs(labels_dir, splits_dir)
    columns = S.label_columns(label_map)
    included = record_labels[record_labels['training_eligible'] == '1']
    included_keys = set(included['record_key'])
    a_manifest = L.read_a_manifest()
    tables = {}

    # 1 held-out isolation
    bad = {d: int(((r['dataset'] == d) != (r['split'] == 'test')).sum()) for d, r in rotations.items()}
    qa.add(1, 'Held-out isolation', 'PASS' if not any(bad.values()) else 'FAIL',
           'in every rotation, split==test exactly for the held-out dataset' if not any(bad.values())
           else f'violations per rotation: {bad}')

    # 2 disjointness
    dupes = {d: int(r.duplicated(['dataset', 'record_id']).sum()) for d, r in rotations.items()}
    qa.add(2, 'Disjointness', 'PASS' if not any(dupes.values()) else 'FAIL',
           'each (dataset, record_id) appears once per rotation' if not any(dupes.values())
           else f'duplicate keys: {dupes}')

    # 3 coverage
    cover = {d: (len(r), set(r['record_key']) == included_keys) for d, r in rotations.items()}
    ok = all(n == len(included_keys) and same for n, same in cover.values())
    qa.add(3, 'Coverage', 'PASS' if ok else 'FAIL',
           f'every rotation has exactly the {len(included_keys):,} included records' if ok else str(cover))

    # 4 group integrity (independent of group_id: also patient_id and hash directly)
    problems = []
    for d, r in rotations.items():
        dev = r[r['split'] != 'test']
        for column in ('group_id', 'patient_id', 'physical_sha256'):
            values = dev[dev[column] != ''].groupby(column)['split'].nunique()
            if (values > 1).any():
                problems.append(f'{d}:{column}:{int((values > 1).sum())}')
    qa.add(4, 'Group integrity', 'PASS' if not problems else 'FAIL',
           'no group, known patient or waveform hash in both train and val (any rotation)'
           if not problems else ', '.join(problems))

    # 5 duplicates
    hashes = included[included['physical_sha256'] != '']
    per_hash = hashes.groupby('physical_sha256')['dataset'].nunique()
    cross = int((per_hash > 1).sum())
    leaks = {}
    for d, r in rotations.items():
        test_h = set(r.loc[r['split'] == 'test', 'physical_sha256'])
        dev_h = set(r.loc[r['split'] != 'test', 'physical_sha256'])
        leaks[d] = len((test_h & dev_h) - {''})
    within = {}
    for ds in L.DATASETS:
        sizes = hashes[hashes['dataset'] == ds].groupby('physical_sha256').size()
        within[ds] = int((sizes > 1).sum())
    ok = cross == 0 and not any(leaks.values())
    qa.add(5, 'Duplicates', 'PASS' if ok else 'FAIL',
           f'cross-dataset duplicate groups among included = {cross}; test/dev shared hashes per rotation = '
           f'{leaks}; within-dataset duplicate groups (kept together) = {within}')
    tables['within_dup_groups'] = within

    # 6 duplicate label conflicts (informational) + PTB-XL cross-patient duplicate spot-check
    dup_groups = hashes[hashes.duplicated('physical_sha256', keep=False)]
    conflicts, cross_patient = [], []
    for sha, g in dup_groups.groupby('physical_sha256', sort=True):
        dx = {frozenset(L.code_set(x, {})) for x in g['raw_diagnosis']}
        ys = {tuple(row) for row in g[columns].itertuples(index=False)}
        if len(dx) > 1:
            conflicts.append(dict(dataset=g['dataset'].iloc[0], records='; '.join(g['record_id']),
                                  y_differs=len(ys) > 1))
        pids = set(g['patient_id']) - {''}
        if len(pids) > 1:
            cross_patient.append(dict(dataset=g['dataset'].iloc[0], records='; '.join(g['record_id']),
                                      patient_ids='; '.join(sorted(pids)),
                                      same_raw_diagnosis=len(dx) == 1, y_differs=len(ys) > 1))
    conflict_by_ds = {ds: sum(c['dataset'] == ds for c in conflicts) for ds in L.DATASETS}
    qa.add(6, 'Duplicate label conflicts', 'INFO',
           f'within-dataset duplicate groups with different raw_diagnosis: {conflict_by_ds} '
           f'({sum(c["y_differs"] for c in conflicts)} differ in the K labels); '
           f'PTB-XL duplicate groups spanning >1 patient_id: {len(cross_patient)} (grouped together)')
    tables['conflicts'], tables['cross_patient'] = conflicts, cross_patient

    # 7 label integrity
    expected = [f'y_{lab["abbrev"]}' for lab in sorted(label_map['labels'], key=lambda x: x['index'])]
    issues = []
    if columns != expected or label_map['K'] != len(columns):
        issues.append('label_map order/K mismatch')
    if meta['label_columns'] != columns:
        issues.append('split_meta label_columns mismatch')
    truth = included.set_index('record_key')[columns]
    for d, r in rotations.items():
        if [c for c in r.columns if c.startswith('y_')] != columns:
            issues.append(f'{d}: column order')
        if not r[columns].isin(['0', '1']).all().all():
            issues.append(f'{d}: non-binary/blank labels')
        if not r.set_index('record_key')[columns].sort_index().equals(truth.sort_index()):
            issues.append(f'{d}: labels differ from record_labels')
    qa.add(7, 'Label integrity', 'PASS' if not issues else 'FAIL',
           f'K={len(columns)} columns {columns} binary, in label_map order, identical to record_labels'
           if not issues else '; '.join(issues))

    # 8 evaluability
    rows, fail, warn = [], [], []
    for d, r in rotations.items():
        for split in S.SPLITS:
            sub = r[r['split'] == split]
            for c in columns:
                pos = int(sub[c].astype(int).sum())
                rows.append(dict(held_out=d, split=split, label=c, n=len(sub), positives=pos,
                                 prevalence=round(pos / len(sub), 4) if len(sub) else 0.0))
                if pos == 0 or pos == len(sub):
                    fail.append(f'{d}/{split}/{c}')
                elif pos < 30:
                    warn.append(f'{d}/{split}/{c}={pos}')
    evaluability = pd.DataFrame(rows)
    qa.add(8, 'Evaluability', 'FAIL' if fail else ('WARN' if warn else 'PASS'),
           f'single-class: {fail}' if fail else (f'<30 positives: {warn}' if warn else
           f'every rotation x split x label has >= 30 positives and negatives '
           f'(min positives {int(evaluability["positives"].min())})'))
    tables['evaluability'] = evaluability

    # 9 determinism
    if args.skip_rebuild:
        qa.add(9, 'Determinism', 'SKIP', '--skip-rebuild given')
    else:
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            first, second = rebuild(Path(a)), rebuild(Path(b))
        committed = {}
        for name in first:
            folder, file_name = name.split('/', 1)
            base = {'labels': labels_dir, 'qa': qa_dir, 'splits': splits_dir}[folder]
            committed[name] = L.sha256_file(base / file_name) if (base / file_name).exists() else 'missing'
        differ_runs = [n for n in first if first[n] != second.get(n)]
        differ_disk = [n for n in first if first[n] != committed[n]]
        qa.add(9, 'Determinism', 'PASS' if not differ_runs and not differ_disk else 'FAIL',
               f'two fresh rebuilds are byte-identical to each other and to the {len(first)} files on disk'
               if not differ_runs and not differ_disk else
               f'differ between runs: {differ_runs}; differ from disk: {differ_disk}')

    # 10 upstream consistency with A
    issues = []
    a_sha = L.sha256_file(L.A_MANIFEST)
    if a_sha != meta['upstream']['a_manifest_gzip_sha256']:
        issues.append('A manifest hash != split_meta pin')
    for d, r in rotations.items():
        joined = r.merge(a_manifest, on=['dataset', 'record_id'], how='left', suffixes=('', '_a'),
                         indicator=True)
        if (joined['_merge'] != 'both').any():
            issues.append(f'{d}: rows missing from A')
        for column in ('relative_header', 'raw_diagnosis', 'patient_id', 'patient_identity_status',
                       'physical_sha256', 'signal_eligible'):
            if not (joined[column] == joined[f'{column}_a']).all():
                issues.append(f'{d}: {column} differs from A')
        if not (joined['signal_eligible_a'] == '1').all():
            issues.append(f'{d}: contains A-excluded rows')
    rl = record_labels.set_index(['dataset', 'record_id'])
    a_excl = a_manifest[a_manifest['signal_eligible'] != '1']
    carried = rl.loc[list(zip(a_excl['dataset'], a_excl['record_id']))]
    if not (carried['exclusion_reasons'].to_numpy() == a_excl['exclusion_reasons'].to_numpy()).all():
        issues.append('A exclusion reasons not carried verbatim')
    if not (carried['training_eligible'] == '0').all():
        issues.append('an A-excluded row is training-eligible')
    b_excl = record_labels[(record_labels['signal_eligible'] == '1') & (record_labels['training_eligible'] != '1')]
    b_ok = (len(b_excl) == 71 and set(b_excl['dataset']) == {'Ningbo'} and
            b_excl['exclusion_reasons'].str.fullmatch(rf'{L.B_DUPLICATE_REASON}:\S+').all())
    if not b_ok:
        issues.append(f'B exclusions are not exactly the 71 Ningbo copies ({len(b_excl)})')
    js = rl.loc[('Ningbo', 'JS13118')]
    in_splits = any((r['record_key'] == 'Ningbo/JS13118').any() for r in list(rotations.values()) + list(smokes.values()))
    if js['signal_eligible'] != '0' or js['exclusion_reasons'] != 'header_checksum_mismatch' or in_splits:
        issues.append('JS13118 not excluded as A decided')
    s230 = rl.loc[('Ningbo', 'S23074')]
    if s230['training_eligible'] != '1' or not all((r['record_key'] == 'Ningbo/S23074').any() for r in rotations.values()):
        issues.append('S23074 not kept')
    qa.add(10, 'Upstream consistency with A', 'PASS' if not issues else 'FAIL',
           'all rows join to A (signal_eligible=1, identical path/dx/patient/hash); A manifest hash == pin; '
           'A reasons carried verbatim; B exclusions = 71 Ningbo copies; JS13118 excluded; S23074 kept'
           if not issues else '; '.join(issues))

    # 11 loader smoke
    data_root = args.data_root
    if not data_root or not Path(data_root).is_dir():
        qa.add(11, 'Loader smoke', 'SKIP', 'no --data-root / $ECG_DATA_ROOT; run where the raw data exist')
    else:
        try:
            from torch.utils.data import DataLoader
            from src.data.loader import ECGDataset, collate_ecg
            shapes = []
            for d in L.DATASETS:
                r = S.load_rotation(d)
                rows = pd.concat([g.head(2) for _, g in r.groupby(['split', 'dataset'], sort=True)])
                ds = ECGDataset(rows.to_dict('records'), data_root=data_root, label_columns=columns,
                                label_mask_columns=S.mask_columns(label_map) or None)
                batch = next(iter(DataLoader(ds, batch_size=len(rows), collate_fn=collate_ecg)))
                assert tuple(batch['waveform'].shape) == (len(rows), 12, 5000)
                assert tuple(batch['labels'].shape) == (len(rows), len(columns))
                assert batch['record_key'] == rows['record_key'].tolist()
                expected_y = rows[columns].astype(float).to_numpy()
                assert (batch['labels'].numpy() == expected_y).all()
                shapes.append(f'{d}:{list(batch["waveform"].shape)}')
            qa.add(11, 'Loader smoke', 'PASS',
                   f'A ECGDataset+collate_ecg, one batch per rotation (train/val/test from every dataset): '
                   f'{", ".join(shapes)}; labels [B,{len(columns)}] and record_key match the manifest')
        except Exception as exc:  # report, do not crash the summary
            qa.add(11, 'Loader smoke', 'FAIL', f'{type(exc).__name__}: {exc}')

    # 12 smoke manifests
    issues = []
    sizes = json.loads(L.LABEL_CONFIG.read_text())['split']['smoke_sizes']
    for d, sm in smokes.items():
        full = rotations[d].set_index('record_key')
        if not set(sm['record_key']) <= set(full.index):
            issues.append(f'{d}: not a subset')
            continue
        if not (full.loc[sm['record_key'], 'split'].to_numpy() == sm['split'].to_numpy()).all():
            issues.append(f'{d}: split differs from rotation')
        counts = sm['split'].value_counts().to_dict()
        if counts != {k: v for k, v in sizes.items()}:
            issues.append(f'{d}: sizes {counts}')
        if ((sm['dataset'] == d) != (sm['split'] == 'test')).any():
            issues.append(f'{d}: isolation')
        for split in ('val', 'test'):
            pos = sm.loc[sm['split'] == split, columns].astype(int).sum()
            if (pos == 0).any():
                issues.append(f'{d}/{split}: label with 0 positives {list(pos[pos == 0].index)}')
    qa.add(12, 'Smoke manifests', 'PASS' if not issues else 'FAIL',
           f'4 smoke manifests are {sizes} subsets of their rotation, same roles, every label positive in val/test'
           if not issues else '; '.join(issues))

    # 13 split_meta freshness
    stale = [n for n, h in meta['files'].items() if L.sha256_file(splits_dir / n) != h]
    if meta['label_map_sha256'] != L.sha256_file(labels_dir / 'label_map.json'):
        stale.append('label_map.json')
    if meta['record_labels_sha256'] != L.sha256_file(labels_dir / 'record_labels.csv.gz'):
        stale.append('record_labels.csv.gz')
    qa.add(13, 'split_meta freshness', 'PASS' if not stale else 'FAIL',
           'split_meta.json hashes match every manifest on disk' if not stale else f'stale: {stale}')

    return qa, dict(record_labels=record_labels, label_map=label_map, meta=meta, rotations=rotations,
                    columns=columns, **tables)


# ------------------------------------------------------------------- summary
def md_table(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '|'.join('---' for _ in cols) + '|']
    for row in frame.itertuples(index=False):
        lines.append('| ' + ' | '.join(('yes' if v else 'no') if isinstance(v, bool) else
                                       f'{v:,}' if isinstance(v, int) else str(v) for v in row) + ' |')
    return '\n'.join(lines)


def pct(x):
    return f'{100 * x:.1f}%'


def write_summary(qa: QA, ctx: dict, data_root_used: bool):
    rl, columns, rotations, meta = ctx['record_labels'], ctx['columns'], ctx['rotations'], ctx['meta']
    audit = json.loads((L.LABELS_DIR / 'label_audit.json').read_text())
    excl = pd.DataFrame(audit['exclusions'])
    out = []
    w = out.append
    w('# Person B QA summary: labels, splits and dataset QA\n')
    w(f'Generated by `python -m scripts.qa_splits` on {date.today().isoformat()}. '
      f'Label map **{ctx["label_map"]["version"]}** (frozen {ctx["label_map"]["frozen_at"]}, K = {len(columns)}). '
      f'Upstream: Person A commit `{meta["upstream"]["a_commit"][:7]}`, manifest gzip SHA256 '
      f'`{meta["upstream"]["a_manifest_gzip_sha256"][:12]}…`. Seed {meta["seed"]}.\n')

    w('## 1. QA checks\n')
    w(md_table(pd.DataFrame(qa.results)[['check', 'name', 'status', 'detail']]))
    w('')
    w(f'Overall: **{"FAIL" if qa.failed else "PASS"}**' +
      ('' if data_root_used else ' (loader smoke skipped: no raw data root given)') + '\n')

    w('## 2. Dataset status after sanitization\n')
    t = excl[['dataset', 'indexed', 'a_flat_lead', 'a_nonfinite_signal', 'a_severe_adc_saturation',
              'a_header_checksum_mismatch', 'a_excluded', 'b_duplicate_of_chapman_shaoxing', 'included',
              'has_patient_id']].copy()
    t['within_dup_groups'] = t['dataset'].map(ctx['within_dup_groups'])
    total = t.drop(columns='dataset').sum(numeric_only=True)
    t.loc[len(t)] = ['**Total**'] + [int(v) for v in total]
    w(md_table(t.astype({c: int for c in t.columns if c != 'dataset'})))
    w('\nA reason counts overlap (14 Ningbo records carry two reasons). `a_excluded` counts records. '
      'A\'s `quality_flags` are informational and not used as exclusions.\n')
    w('**Exclusions, in words**\n')
    w('- **A\'s exclusions are adopted as-is** (`signal_eligible = 0`, reasons copied verbatim, never re-admitted).')
    w('- **`ningbo/JS13118`**: A `header_checksum_mismatch` (all 12 per-lead WFDB checksums fail; '
      'evidence `outputs/data/integrity_exclusions.json`). B independently found that `JS13118.mat` fails '
      'PhysioNet\'s own `SHA256SUMS.txt`, and a fresh PhysioNet download is byte-identical, so it is an upstream defect. '
      'Excluded from every split and every support/prevalence number.')
    b = audit['b_duplicate_copies']
    w(f'- **{b["count"]} Ningbo records removed as exact copies of Chapman-Shaoxing records** '
      f'(`duplicate_of_chapman_shaoxing:<Chapman record_id>`, matched on A\'s `physical_sha256`). '
      f'{b["label_conflicting_pairs"]} of the pairs have different `raw_diagnosis`; the Chapman-Shaoxing copy keeps its labels. '
      'List with both diagnoses: `manifests/qa/excluded_records.csv`. This is B\'s only exclusion.')
    w('- **Known upstream quirks**: `ningbo/g13/S23074.hea` names `JS23074.mat`. A reads the signal file from the header, so the record '
      'is repaired and kept as `(Ningbo, S23074)`, never aliased. PTB-XL writes unit `mv`; A reads units case-insensitively.')
    hc = L.QA_DIR / 'header_crosscheck.json'
    if hc.exists():
        h = json.loads(hc.read_text())
        w(f'- Header cross-check: {h["records_checked"]:,} headers parsed, {len(h["dx_mismatches"])} `# Dx` mismatches with A\'s '
          f'`raw_diagnosis`, {len(h["missing_headers"])} missing. Codes absent from both official mapping files: '
          f'{sum(len(v) for v in audit["codes_absent_from_mapping"].values())}.')
    w('')

    w('## 3. Frozen labels (label map v1)\n')
    lm = ctx['label_map']
    w(md_table(pd.DataFrame([dict(index=l['index'], column=l['column'], name=l['name'],
                                  rule=l['definition_rule']) for l in lm['labels']])))
    w(f'\nEquivalent codes merged first (official Challenge scoring): '
      + ', '.join(f'`{a}`→`{b}`' for a, b in lm['equivalent_codes'].items())
      + '. Support rule: ≥ 100 positives in every dataset on the included set; all four pass. '
      'Records with none of the K labels are all-zero (true negatives). No masks (`mask_columns = []`).\n')
    inc = pd.DataFrame(audit['label_counts_included']).set_index('dataset')
    idx = pd.DataFrame(audit['label_counts_indexed']).set_index('dataset')
    rows = []
    for ds in L.DATASETS:
        row = {'dataset': ds, 'n included': int(inc.loc[ds, 'n'])}
        for c in columns + ['none_of_K']:
            row[c] = f'{int(inc.loc[ds, c]):,} ({pct(inc.loc[ds, c] / inc.loc[ds, "n"])})'
        rows.append(row)
    w('**Positives on the included set (prevalence):**\n')
    w(md_table(pd.DataFrame(rows)))
    rows = []
    for ds in L.DATASETS:
        row = {'dataset': ds, 'n indexed': int(idx.loc[ds, 'n'])}
        for c in columns:
            row[c] = f'{pct(idx.loc[ds, c] / idx.loc[ds, "n"])} → {pct(inc.loc[ds, c] / inc.loc[ds, "n"])}'
        rows.append(row)
    w('\n**Cleaning effect, prevalence over all indexed → included records:**\n')
    w(md_table(pd.DataFrame(rows)))
    ning_ex = rl[(rl['dataset'] == 'Ningbo') & (rl['signal_eligible'] != '1')]
    w(f'\nNingbo\'s {len(ning_ex):,} A-excluded records are label-skewed: '
      + ', '.join(f'{c} {pct(ning_ex[c].astype(int).mean())}' for c in columns)
      + ' (compare the included column above). This is why splits are built after filtering.\n')

    w('**NSR definition decision (Person B, 2026-11-07: harmonized rule; rationale in `doc/B_process.md`).** Code 426783006 is "sinus rhythm" in the '
      'official mapping. In PTB-XL it co-occurs with SB/STach/AF/AFL (sinus rhythm at any rate); in the other datasets the '
      'rhythm labels are mutually exclusive. `y_NSR` therefore requires 426783006 and none of SB/STach/AF/AFL, in every dataset:\n')
    nsr = audit['nsr_definition']['counts']
    w(md_table(pd.DataFrame([dict(dataset=d, raw_426783006=v['raw_code_426783006'], harmonized_y_NSR=v['harmonized'],
                                  changed=v['raw_code_426783006'] - v['harmonized'],
                                  prevalence=f'{pct(v["raw_code_426783006"] / v["n_included"])} → '
                                             f'{pct(v["harmonized"] / v["n_included"])}')
                             for d, v in nsr.items()])))
    co = L.read_table(L.LABELS_DIR / 'rhythm_cooccurrence.csv')
    co = co[co['rhythm'] == 'NSR'][['dataset', 'NSR', 'SB', 'STach', 'AF', 'AFL', 'SA']]
    w('\nRaw rhythm co-occurrence with 426783006 on the included set (full table: `manifests/labels/rhythm_cooccurrence.csv`):\n')
    w(md_table(co.astype({c: int for c in co.columns if c != 'dataset'})))
    w('\nStructural absences outside K (not used as negatives anywhere because they are not in K): AF absent in Ningbo '
      '(coded as AFL), sinus arrhythmia absent in Chapman-Shaoxing, PVC/VPB absent in PTB-XL (coded 164884008). '
      'If K grows to include such a label, it needs per-dataset masks (`m_<abbrev>`).\n')

    w('## 4. Experimental split: four held-out rotations\n')
    w('Rows = rotation (held-out dataset); cells = role of each dataset. Train/val membership of a record is the same in '
      'every rotation where its dataset is in the development pool.\n')
    diag = pd.DataFrame([{'held out': d, **{ds: ('**TEST**' if ds == d else 'train/val') for ds in L.DATASETS}}
                         for d in L.DATASETS])
    w(md_table(diag))
    rows = []
    for d, r in rotations.items():
        row = {'held out': d}
        for split in S.SPLITS:
            row[split] = int((r['split'] == split).sum())
        dev = r[r['split'] != 'test']
        row['val % of dev'] = pct(row['val'] / len(dev))
        row['dev composition (train+val)'] = ', '.join(
            f'{ds} {int((dev["dataset"] == ds).sum()):,}' for ds in L.DATASETS if ds != d)
        rows.append(row)
    w('\n' + md_table(pd.DataFrame(rows)))
    split_counts = []
    for d, r in rotations.items():
        for split in S.SPLITS:
            for ds in L.DATASETS:
                n = int(((r['split'] == split) & (r['dataset'] == ds)).sum())
                if n:
                    split_counts.append(dict(held_out=d, split=split, dataset=ds, n=n))
    L.write_table(pd.DataFrame(split_counts), L.QA_DIR / 'split_counts.csv')
    w('\nGrouping: connected components over shared non-empty `patient_id` (PTB-XL only, from A\'s validated recovery) and '
      'shared `physical_sha256` within a dataset. Georgia, Chapman-Shaoxing and Ningbo have no reliable patient IDs, so they '
      'are split at record level plus exact-duplicate grouping (documented limitation). Patient identity is never inferred '
      'from record names. Smoke manifests (`smoke_heldout_<D>.csv.gz`, 700/150/150) exist for all four rotations.\n')

    cp = ctx['cross_patient']
    w(f'**PTB-XL duplicate waveforms spanning two patient IDs ({len(cp)} groups, spot-check):** kept in one group, so they '
      'never straddle train/val.\n')
    if cp:
        w(md_table(pd.DataFrame(cp)))
    w('')

    w('## 5. Evaluability and prior shift (for F)\n')
    ev = ctx['evaluability']
    piv = ev.pivot_table(index=['held_out', 'split'], columns='label', values='positives', aggfunc='sum').reset_index()
    piv = piv[['held_out', 'split'] + columns]
    w('Positives per rotation × split × label:\n')
    w(md_table(piv.astype({c: int for c in columns})))
    shift = []
    for d, r in rotations.items():
        dev, val, test = r[r['split'] != 'test'], r[r['split'] == 'val'], r[r['split'] == 'test']
        for c in columns:
            p_dev, p_val, p_test = (x[c].astype(int).mean() for x in (dev, val, test))
            shift.append(dict(held_out=d, label=c, dev_prevalence=p_dev, val_prevalence=p_val,
                              test_prevalence=p_test, gap_test_minus_dev=p_test - p_dev))
    shift = pd.DataFrame(shift)
    L.write_table(shift.round(4), L.QA_DIR / 'prior_shift.csv')
    piv2 = shift.assign(cell=lambda f: f.apply(lambda x: f'{pct(x.dev_prevalence)} → {pct(x.test_prevalence)}', axis=1)) \
        .pivot(index='held_out', columns='label', values='cell').reindex(L.DATASETS).reset_index()
    w('\nPrior shift, dev-pool prevalence → held-out test prevalence (`manifests/qa/prior_shift.csv`). '
      'F1 thresholds tuned on dev validation will transfer imperfectly, most visibly for NSR/SB when PTB-XL is held out:\n')
    w(md_table(piv2[['held_out'] + columns]))
    conflicts = ctx['conflicts']
    w(f'\nWithin-dataset duplicate groups with different `raw_diagnosis`: {len(conflicts)} '
      f'({sum(c["y_differs"] for c in conflicts)} differ in the K labels). They stay in the same split; listed in '
      '`manifests/qa/qa_results.json`.\n')

    w('## 6. Files\n')
    w('- `manifests/labels/label_map.json`: frozen label map (index order = `[K]` tensor order).')
    w('- `manifests/labels/record_labels.csv.gz`: all 77,333 A rows with `training_eligible`, reasons, `y_*`.')
    w('- `manifests/splits/rotation_heldout_<D>.csv.gz`, `smoke_heldout_<D>.csv.gz`, `split_meta.json`.')
    w('- `manifests/labels/label_support_raw.csv`, `rhythm_cooccurrence.csv`, `label_audit.json`.')
    w('- `manifests/qa/excluded_records.csv`, `prior_shift.csv`, `split_counts.csv`, `qa_results.json`.')
    (L.QA_DIR / 'qa_summary.md').write_text('\n'.join(out) + '\n')
    L.write_json(dict(overall='FAIL' if qa.failed else 'PASS', checks=qa.results,
                      duplicate_label_conflicts=conflicts, ptbxl_cross_patient_duplicates=cp),
                 L.QA_DIR / 'qa_results.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', default=os.environ.get('ECG_DATA_ROOT'),
                        help='Challenge training/ directory for the loader smoke check (default $ECG_DATA_ROOT)')
    parser.add_argument('--skip-rebuild', action='store_true',
                        help='verification/read-only mode: skip check 9 and do not rewrite committed QA artifacts')
    args = parser.parse_args()
    qa, ctx = run_checks(args)
    if args.skip_rebuild:
        print(f'\nOverall: {"FAIL" if qa.failed else "PASS"} (read-only; QA artifacts not rewritten)')
    else:
        write_summary(qa, ctx, bool(args.data_root and Path(args.data_root).is_dir()))
        print(f'\nOverall: {"FAIL" if qa.failed else "PASS"} -> manifests/qa/qa_summary.md')
    raise SystemExit(1 if qa.failed else 0)


if __name__ == '__main__':
    main()
