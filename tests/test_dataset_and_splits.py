from collections import Counter

from config import DATA, read_json
from dataset import add_rows, dataset_ready, select_rows, vocabulary


def test_manifest_and_splits_no_leakage():
    rows = read_json(DATA / 'ground_truth.json')
    splits = read_json(DATA / 'splits.json')
    dev_ids = set(splits['dev'])
    test_ids = set(splits['test'])
    assert len(rows) == 312
    assert len(dev_ids) == 94
    assert len(test_ids) == 218
    assert not (dev_ids & test_ids)
    assert dataset_ready(rows)

    row_map = {r['clip_id']: r for r in rows}
    for row in rows:
        if 'parent_clip' in row:
            assert (row['clip_id'] in dev_ids) == (row['parent_clip'] in dev_ids)

    dev_groups = {row_map[cid].get('split_group') for cid in dev_ids if row_map[cid].get('split_group')}
    test_groups = {row_map[cid].get('split_group') for cid in test_ids if row_map[cid].get('split_group')}
    assert not (dev_groups & test_groups)


def test_vocabulary_and_select_rows():
    labels = vocabulary()
    assert len(labels) == 51
    assert 'none' not in labels
    assert len(select_rows('dev', limit=5)) == 5
    assert len(select_rows('test')) == 218
    counts = Counter(r['category'] for r in select_rows('all'))
    assert counts['stress'] == 120


def test_cross_platform_add_rows_deduplication(tmp_path):
    manifest = tmp_path / 'ground_truth.json'
    lock = tmp_path / '.manifest.lock'
    add_rows([{'clip_id': 'a.mp4', 'species': 'ocelot'}], manifest_path=manifest, lock_path=lock)
    add_rows([{'clip_id': 'a.mp4', 'species': 'puma'}, {'clip_id': 'b.mp4', 'species': 'puma'}],
             manifest_path=manifest, lock_path=lock)
    saved = read_json(manifest)
    assert len(saved) == 2
    assert saved[0]['species'] == 'ocelot'
    assert saved[1]['clip_id'] == 'b.mp4'
