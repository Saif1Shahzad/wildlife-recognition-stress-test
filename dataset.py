"""Manifest operations shared by dataset tools and runners."""
from collections import Counter
import fcntl

from config import DATA, read_json, write_json

MANIFEST = DATA / 'ground_truth.json'
CLIPS = DATA / 'clips'
SPLITS = DATA / 'splits.json'
ACQUISITION = DATA / 'acquisition'


def add_rows(additions):
    with (DATA / '.manifest.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        rows = read_json(MANIFEST)
        known = {row['clip_id'] for row in rows}
        for row in additions:
            if row['clip_id'] not in known:
                rows.append(row)
                known.add(row['clip_id'])
        write_json(MANIFEST, rows)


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
