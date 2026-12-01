"""Score predictions on a named data split with explicit coverage and intervals."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

from config import read_json, settings, write_json
from dataset import select_rows
from eval.metrics import confidence_intervals, measure


def load_predictions(path):
    return read_json(path)['predictions']


def evaluate(rows, predictions, reference=None, allow_partial=False):
    groups = {'overall': list(rows)}
    buckets = defaultdict(list)
    for row in rows:
        buckets[row['category']].append(row)
    groups.update(buckets)
    params = settings()
    lookup = {r['clip_id']: r.get('split_group', r.get('parent_clip', r['clip_id'])) for r in rows}
    missing = [r['clip_id'] for r in rows if r['clip_id'] not in predictions or
               (reference is not None and r['clip_id'] not in reference)]
    if missing and not allow_partial:
        raise ValueError(f'Missing predictions for {len(missing)} clips. First missing: {missing[0]}')
    output = {}
    for name, group in groups.items():
        triples = [(row, predictions.get(row['clip_id'], {}),
                    reference.get(row['clip_id'], {}) if reference is not None else None) for row in group]
        metrics = measure([(t, p) for t, p, _ in triples])
        metrics['ci95'] = confidence_intervals(triples, lookup, params['bootstrap_samples'], params['seed'])
        if reference is not None:
            reference_metrics = measure([(t, r) for t, _, r in triples])
            metrics['reference'] = reference_metrics
            metrics['paired_delta'] = {key.removeprefix('delta_'): metrics[key.removeprefix('delta_')]
                                       - reference_metrics[key.removeprefix('delta_')]
                                       for key in metrics['ci95'] if key.startswith('delta_')
                                       and metrics[key.removeprefix('delta_')] is not None
                                       and reference_metrics[key.removeprefix('delta_')] is not None}
        output[name] = metrics
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--split', choices=('dev', 'test'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    results = evaluate(select_rows(args.split), load_predictions(args.predictions),
                       load_predictions(args.reference) if args.reference else None, args.allow_partial)
    write_json(args.output, results)
    with args.output.with_suffix('.csv').open('w', newline='') as handle:
        fields = [key for key in results['overall'] if key not in ('ci95', 'reference', 'paired_delta')]
        writer = csv.DictWriter(handle, ['category', *fields], extrasaction='ignore')
        writer.writeheader()
        for category, row in results.items():
            writer.writerow({'category': category, **row})
    print(args.output)


if __name__ == '__main__':
    main()
