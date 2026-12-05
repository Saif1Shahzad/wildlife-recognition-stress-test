"""Manifest operations shared by dataset tools and runners."""
from collections import Counter
from contextlib import contextmanager
import os

from config import DATA, read_json, write_json

MANIFEST = DATA / 'ground_truth.json'
CLIPS = DATA / 'clips'
SPLITS = DATA / 'splits.json'
ACQUISITION = DATA / 'acquisition'


@contextmanager
def _locked_manifest(lock_path):
    """Cross-platform advisory file lock for concurrent manifest updates."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+', encoding='utf-8') as handle:
        if os.name == 'nt':
            import msvcrt

            handle.seek(0)
            if handle.tell() == 0 and os.path.getsize(lock_path) == 0:
                handle.write('0')
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def add_rows(additions, manifest_path=None, lock_path=None):
    target = manifest_path or MANIFEST
    lock = lock_path or (target.parent / '.manifest.lock')
    with _locked_manifest(lock):
        rows = read_json(target) if target.exists() else []
        known = {row['clip_id'] for row in rows}
        for row in additions:
            if row['clip_id'] not in known:
                rows.append(row)
                known.add(row['clip_id'])
        write_json(target, rows)


def select_rows(split, limit=None):
    rows = read_json(MANIFEST)
    if split != 'all':
        ids = set(read_json(SPLITS)[split])
        rows = [row for row in rows if row['clip_id'] in ids]
    if limit is not None:
        rows = rows[:limit]
    return rows


def vocabulary():
    return sorted({row['species'] for row in read_json(MANIFEST) if not row['is_empty']})


def dataset_ready(rows):
    counts = Counter(row['category'] for row in rows)
    return 20 <= counts['aerial'] <= 25 and 40 <= counts['empty'] <= 60 and counts['stress'] == 120
