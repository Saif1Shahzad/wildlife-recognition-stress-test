"""Seeded category split. Derived clips and source events stay together."""
from collections import Counter, defaultdict
from random import Random

from config import DOCS, read_json, settings, write_json
from dataset import CLIPS, MANIFEST, SPLITS, dataset_ready


def main():
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    params = settings()
    rng = Random(params['seed'])
    rows = read_json(MANIFEST)
    row_map = {row['clip_id']: row for row in rows}
    if len(row_map) != len(rows):
        raise ValueError('Manifest contains duplicate clip IDs')
    groups = defaultdict(list)
    for row in rows:
        if not (CLIPS / row['clip_id']).is_file():
            raise FileNotFoundError(row['clip_id'])
        parent = row_map[row.get('parent_clip', row['clip_id'])]
        group = parent.get('split_group', parent['clip_id'])
        groups[parent['category'], group].append(row)
    categories = defaultdict(list)
    for (category, _), group in sorted(groups.items()):
        categories[category].append(group)
    splits = {'dev': [], 'test': []}
    for category, buckets in sorted(categories.items()):
        rng.shuffle(buckets)
        target = round(sum(map(len, buckets)) * params['dev_fraction'])
        dev_count = 0
        for bucket in buckets:
            if abs(target - dev_count - len(bucket)) < abs(target - dev_count):
                dest = 'dev'
                dev_count += len(bucket)
            else:
                dest = 'test'
            splits[dest].extend(row['clip_id'] for row in bucket)
    write_json(SPLITS, splits)
    counts = {key: Counter(row_map[i]['category'] for i in ids) for key, ids in splits.items()}
    table = ['| Category | Dev | Test |', '| --- | ---: | ---: |']
    for category in sorted({row['category'] for row in rows}):
        table.append(f'| {category} | {counts["dev"][category]} | {counts["test"][category]} |')
    ready = dataset_ready(rows)
    card = '# Dataset card\n\n' + ('Provisional split while dataset preparation is in progress.\n\n' if not ready else '')
    card += '\n'.join(table) + '\n\n'
    card += ('SA-FARI clips and existing labels were supplied with the workspace. Controlled stress clips '
             'inherit the labels and split of their clean source. Aerial counts refer to distinct visible '
             'annotated tracks per clip. Caltech negatives are camera-triggered image bursts encoded '
             'as videos. Single-image events use a repeated frame when included. Caltech events from the same camera '
             'and aerial cuts from the same source video stay in the same split. SA-FARI camera identifiers were unavailable '
             'in the supplied manifest.\n\n'
             'Review image content for incidental human presence before redistribution. Use the restrictions '
             'attached to each source.\n\n'
             '- SA-FARI uses CC BY-NC 4.0. [Dataset card](https://huggingface.co/datasets/facebook/SA-FARI)\n'
             '- Caltech Camera Traps uses CDLA-Permissive. [Dataset page](https://lila.science/datasets/caltech-camera-traps)\n'
             '- The KABR-derived Drone Maneuver Test-Clip Library uses CC BY 4.0. '
             '[Dataset card](https://huggingface.co/datasets/imageomics/drone-maneuver-clips)\n')
    empty_events = [row for row in rows if row['category'] == 'empty']
    if empty_events:
        card += f"\nEmpty events encoded from a single image: {sum(r.get('event_frames') == 1 for r in empty_events)}.\n"
    (DOCS / 'dataset_card.md').write_text(card)
    print('\n'.join(table))


if __name__ == '__main__':
    main()
