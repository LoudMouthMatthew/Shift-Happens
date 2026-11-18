"""Local-filesystem durable writes for feature extraction; no raw-data imports.

Publication and state commits are separate. A published file absent from the
committed progress record is uncommitted, even if its bytes happen to be valid.
A process-lifetime advisory lock serializes extraction writers on supported
local POSIX filesystems. No object-store transaction support is claimed.
"""
from __future__ import annotations

import errno
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import tempfile


def sync_directory(directory):
    """Persist directory entries on local POSIX filesystems where supported."""
    if os.name == 'nt':
        return
    descriptor = os.open(directory, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    try:
        try:
            os.fsync(descriptor)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
                raise
    finally:
        os.close(descriptor)


def json_digest(value):
    import hashlib
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


@contextmanager
def extraction_lock(directory, *, create=False, workflow='extraction'):
    """Never unlink/steal the lock file; the OS releases the lock on process exit.

    Resume opens an existing lock read-only, so invalid requests do not create
    or rewrite files. Fresh initialization exclusively creates its lock file.
    """
    try:
        import fcntl
    except ImportError as exc:
        raise RuntimeError(f'{workflow.capitalize()} resume requires local POSIX flock support') from exc
    if workflow not in ('extraction', 'baseline'):
        raise ValueError('Unsupported lock workflow')
    lock = Path(directory)/f'.{workflow}.lock'
    if lock.is_symlink():
        raise ValueError(f'{workflow.capitalize()} lock must not be a symlink')
    if not create and not lock.is_file():
        raise ValueError(f'Missing or invalid {workflow} lock/state; use a fresh output directory')
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL if create else os.O_RDONLY
    try:
        descriptor = os.open(lock, flags | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    except FileNotFoundError as exc:
        raise ValueError(f'Missing {workflow} lock/state; use a fresh output directory') from exc
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f'Another {workflow} writer holds this output directory') from exc
        if create:
            os.fsync(descriptor)
            sync_directory(directory)
        yield
    finally:
        os.close(descriptor)


def recovery_inventory(directory, *, planned_chunks, committed_chunks,
                       planned_artifacts, committed_artifacts):
    """Recognize orphan work without mutating anything; reject unknown layouts.

    Return only paths produced by this workflow that lack a state commit. All
    committed files and control files must be regular files, never symlinks.
    Existing quarantine is never consumed or deleted.
    """
    directory = Path(directory)
    finals = set(planned_artifacts)
    controls = {'progress.json', 'INCOMPLETE', '.extraction.lock'}
    candidates = []

    def regular_file(path):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Unexpected extraction file type: {path.relative_to(directory)}')

    def real_directory(path):
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f'Unexpected extraction directory type: {path.relative_to(directory)}')

    for path in directory.iterdir():
        name = path.name
        if name in controls:
            regular_file(path)
        elif name in finals:
            regular_file(path)
            if name not in committed_artifacts:
                candidates.append(path)
        elif re.fullmatch(r'\.(progress\.json|cache\.json|INCOMPLETE)\.[a-z0-9_]{8}\.tmp', name):
            regular_file(path)
            candidates.append(path)
        elif name == 'chunks':
            real_directory(path)
            for chunk in path.iterdir():
                relative = chunk.relative_to(directory).as_posix()
                regular_file(chunk)
                if relative not in planned_chunks:
                    raise ValueError(f'Unknown extraction chunk: {relative}')
                if relative not in committed_chunks:
                    candidates.append(chunk)
        elif name == '.staging':
            real_directory(path)
            for unit in path.iterdir():
                real_directory(unit)
                if not re.fullmatch(r'unit-[a-z0-9_]{8}', unit.name):
                    raise ValueError('Unknown extraction staging directory')
                for staged in unit.iterdir():
                    regular_file(staged)
                    if (staged.name not in finals
                            and f'chunks/{staged.name}' not in planned_chunks):
                        raise ValueError('Unknown extraction staging artifact')
                candidates.append(unit)
        elif name == '.quarantine':
            real_directory(path)
        else:
            raise ValueError(f'Unknown extraction output: {name}')
    return candidates


def quarantine_uncommitted(directory, candidates, *, workflow='extraction'):
    """Preserve recognized orphan bytes as evidence; never treat them as progress."""
    if not candidates:
        return
    directory = Path(directory)
    quarantine = directory/'.quarantine'
    quarantine.mkdir(exist_ok=True)
    recovery = Path(tempfile.mkdtemp(prefix='recovery-', dir=quarantine))
    sync_directory(quarantine)
    sync_directory(directory)
    for source in candidates:
        relative = source.relative_to(directory)
        destination = recovery/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, destination)
        sync_directory(source.parent)
        sync_directory(destination.parent)
        print(f'Quarantined uncommitted {workflow} work: {relative.as_posix()}', flush=True)
    sync_directory(recovery)


def write_json_atomic(path, value):
    """Replace a JSON commit record only after its complete bytes are synced."""
    path = Path(path)
    # Serialize first so invalid state cannot create even a partial state file.
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     prefix=f'.{path.name}.', suffix='.tmp',
                                     delete=False) as stream:
        staged = Path(stream.name)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(staged, path)
    sync_directory(path.parent)


def publish_file(directory, relative_path, writer, validator):
    """Write/verify/sync a staged artifact, then atomically publish without reuse.

    Writer receives a nonexistent temporary path and must close its streams.
    Leave failed staging work for explicit recovery; it is never a committed
    artifact. Only fixed workflow-owned relative paths may be supplied.
    """
    directory = Path(directory)
    relative = Path(relative_path)
    if relative.is_absolute() or '..' in relative.parts or relative == Path('.'):
        raise ValueError('Artifact path must be a nonempty relative path')
    destination = directory / relative
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Artifact already exists: {relative}')
    staging = directory / '.staging'
    staging.mkdir(exist_ok=True)
    # A private directory allows writers using exclusive-create mode.
    unit_directory = Path(tempfile.mkdtemp(prefix='unit-', dir=staging))
    staged = unit_directory / destination.name
    writer(staged)
    with staged.open('rb') as stream:
        os.fsync(stream.fileno())
    validator(staged)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sync_directory(directory)
    os.replace(staged, destination)
    sync_directory(destination.parent)
    unit_directory.rmdir()
    sync_directory(staging)
    return destination
