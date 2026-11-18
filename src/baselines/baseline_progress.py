"""Baseline-only durable state/layout helpers; no model fitting or raw-data imports."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
import tempfile

from src.baselines.extraction_progress import json_digest, sync_directory
from src.evaluation.results import RESULT_COLUMNS, sha256_file


def read_state(path, provenance, plan):
    """Reject malformed/incompatible state and non-prefix units before mutation."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('Missing or invalid baseline progress state')

    def unique_object(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError('Duplicate baseline state key')
            value[key] = item
        return value

    try:
        state = json.loads(path.read_text(), object_pairs_hook=unique_object)
        json_digest(state)  # Reject NaN/Infinity JSON constants too.
    except (OSError, ValueError) as exc:
        raise ValueError('Malformed baseline progress state') from exc
    if (not isinstance(state, dict)
            or set(state) != {'version', 'workflow', 'stage', 'provenance', 'plan', 'units'}
            or type(state['version']) is not int or state['version'] != 1
            or state['workflow'] != 'xgboost-baseline'
            or state['stage'] not in ('running', 'complete')):
        raise ValueError('Unsupported baseline progress schema/stage')
    if json_digest(state['provenance']) != json_digest(provenance):
        raise ValueError('Baseline resume provenance mismatch; restore original inputs/code/settings or use a fresh directory')
    if state['plan'] != plan:
        raise ValueError('Baseline plan differs from the fixed workflow')
    units = state['units']
    if not isinstance(units, list) or len(units) > len(plan):
        raise ValueError('Invalid baseline committed units')
    for name, unit in zip(plan, units):
        if (not isinstance(unit, dict) or set(unit) != {'name', 'files', 'details'}
                or unit['name'] != name or not isinstance(unit['files'], dict)
                or not unit['files'] or not isinstance(unit['details'], dict)
                or not all(isinstance(digest, str) and len(digest) == 64
                           and all(c in '0123456789abcdef' for c in digest)
                           for digest in unit['files'].values())):
            raise ValueError('Baseline committed units must be a valid ordered prefix; no gaps or duplicates')
    if state['stage'] == 'complete' and len(units) != len(plan):
        raise ValueError('Baseline complete state lacks required units')
    return state


def flat_files(directory):
    """Known units contain flat regular-file layouts; never follow symlinks."""
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f'Missing or invalid baseline directory: {directory.name}')
    files = {}
    for path in directory.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Unexpected baseline artifact type: {path.name}')
        files[path.name] = sha256_file(path)
    return files


def publish_directory(output, relative_path, writer, validator):
    """Publish a model bundle or full evaluation directory as one atomic unit."""
    output, relative = Path(output), Path(relative_path)
    if relative.is_absolute() or '..' in relative.parts or relative == Path('.'):
        raise ValueError('Baseline unit path must be relative')
    destination = output/relative
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Baseline unit already exists: {relative}')
    staging = output/'.staging'
    staging.mkdir(exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='unit-', dir=staging))
    staged = temporary/destination.name
    writer(staged)
    files = flat_files(staged)
    for name in files:
        with (staged/name).open('rb') as stream:
            os.fsync(stream.fileno())
    sync_directory(staged)
    validator(staged)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sync_directory(output)
    os.replace(staged, destination)
    sync_directory(destination.parent)
    temporary.rmdir()
    sync_directory(staging)
    return destination


def inventory(output, *, lead_counts, num_labels, prediction_names, committed):
    """Find only recognized uncommitted units; unknown active files abort reuse."""
    output = Path(output)
    candidates = []
    bundles = {f'lead_{lead}' for lead in lead_counts}
    model_files = {'bundle.json', *(f'label_{j}.json' for j in range(num_labels))}
    evaluation_files = {'results.csv', 'evaluation.json', 'auroc_vs_leads.png'}
    committed = set(committed)

    def file(path):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Unexpected baseline file type: {path.relative_to(output)}')

    def directory(path):
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f'Unexpected baseline directory type: {path.relative_to(output)}')

    def flat_layout(path, allowed):
        directory(path)
        for child in path.iterdir():
            file(child)
            if child.name not in allowed:
                raise ValueError(f'Unknown baseline artifact: {child.relative_to(output)}')

    def orphan_file(path):
        file(path)
        if path.relative_to(output).as_posix() not in committed:
            candidates.append(path)

    for path in output.iterdir():
        name = path.name
        if name in ('progress.json', 'INCOMPLETE', '.baseline.lock'):
            file(path)
        elif name == 'config.json':
            orphan_file(path)
        elif re.fullmatch(r'\.(progress\.json|INCOMPLETE)\.[a-z0-9_]{8}\.tmp', name):
            file(path)
            candidates.append(path)
        elif name == 'models':
            directory(path)
            for child in path.iterdir():
                if child.name == 'index.json':
                    orphan_file(child)
                elif child.name in bundles:
                    flat_layout(child, model_files)
                    bundle = (child/'bundle.json').relative_to(output).as_posix()
                    if bundle not in committed:
                        candidates.append(child)
                else:
                    raise ValueError(f'Unknown baseline model artifact: {child.name}')
        elif name == 'predictions':
            directory(path)
            for child in path.iterdir():
                if child.name not in prediction_names:
                    raise ValueError(f'Unknown baseline prediction: {child.name}')
                orphan_file(child)
        elif name == 'evaluation':
            flat_layout(path, evaluation_files)
            if 'evaluation/results.csv' not in committed:
                candidates.append(path)
        elif name == '.staging':
            directory(path)
            for unit in path.iterdir():
                directory(unit)
                if not re.fullmatch(r'unit-[a-z0-9_]{8}', unit.name):
                    raise ValueError('Unknown baseline staging directory')
                children = list(unit.iterdir())
                if len(children) > 1:
                    raise ValueError('Unknown baseline staging layout')
                for child in children:
                    if child.name in bundles:
                        flat_layout(child, model_files)
                    elif child.name == 'evaluation':
                        flat_layout(child, evaluation_files)
                    elif child.name in {'index.json', 'config.json', *prediction_names}:
                        file(child)
                    else:
                        raise ValueError('Unknown baseline staging artifact')
                candidates.append(unit)
        elif name == '.quarantine':
            directory(path)
        else:
            raise ValueError(f'Unknown baseline output: {name}')
    return candidates


def verify_hashes(output, files):
    for name, expected in files.items():
        path = Path(output)/name
        if path.is_symlink() or not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f'Committed baseline artifact missing or hash mismatch: {name}')


def result_rows(path):
    """Restore the existing list-of-dicts return interface from committed CSV."""
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(RESULT_COLUMNS):
            raise ValueError('Baseline results CSV schema mismatch')
        rows = list(reader)
    if not rows:
        raise ValueError('Baseline results CSV is empty')
    for row in rows:
        if set(row) != set(RESULT_COLUMNS) or any(value is None for value in row.values()):
            raise ValueError('Malformed baseline result row')
        try:
            row['lead_count'], row['seed'] = int(row['lead_count']), int(row['seed'])
            row['value'] = float(row['value'])
        except (TypeError, ValueError) as exc:
            raise ValueError('Malformed numeric baseline result') from exc
    return rows
