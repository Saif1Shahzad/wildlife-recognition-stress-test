"""Shared evaluation and paired bootstrap for benchmark runs."""
from collections import defaultdict
from random import Random
from statistics import mean, median


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def measure(pairs):
    positives = [(truth, pred) for truth, pred in pairs if not truth['is_empty']]
    empties = [(truth, pred) for truth, pred in pairs if truth['is_empty']]
    correct_by_species = defaultdict(list)
    for truth, pred in positives:
        correct_by_species[truth['species']].append(pred.get('species') == truth['species'])
    true_empty = sum(p.get('is_empty') is True for _, p in empties)
    predicted_empty = sum(p.get('is_empty') is True for _, p in pairs)
    high = [(t, p) for t, p in pairs if p.get('confidence') == 'high']
    count_errors = [abs(t['animal_count'] - p['animal_count']) for t, p in pairs
                    if p.get('animal_count') is not None]
    timings = [p['latency_seconds'] for _, p in pairs if p.get('latency_seconds') is not None]
    return {
        'n': len(pairs), 'n_non_empty': len(positives), 'n_empty': len(empties),
        'accuracy': ratio(sum(sum(values) for values in correct_by_species.values()), len(positives)),
        'decision_accuracy': ratio(sum(p.get('is_empty') == t['is_empty'] and
                                       p.get('species') == ('none' if t['is_empty'] else t['species'])
                                       for t, p in pairs), len(pairs)),
        'macro_accuracy': mean(map(mean, correct_by_species.values())) if correct_by_species else None,
        'empty_rate': ratio(predicted_empty, len(pairs)),
        'empty_precision': ratio(true_empty, predicted_empty),
        'empty_recall': ratio(true_empty, len(empties)),
        'empty_f1': ratio(2 * true_empty, len(empties) + predicted_empty) if empties else None,
        'empty_false_positive_rate': ratio(sum(p.get('is_empty') is False for _, p in empties), len(empties)),
        'animal_false_rejection_rate': ratio(sum(p.get('is_empty') is True for _, p in positives), len(positives)),
        'high_accuracy': ratio(sum(p.get('species') == ('none' if t['is_empty'] else t['species'])
                                   for t, p in high), len(high)),
        'high_coverage': ratio(len(high), len(pairs)),
        'counting_mae': mean(count_errors) if count_errors else None,
        'latency_mean': mean(timings) if timings else None,
        'latency_median': median(timings) if timings else None,
        'parse_errors': sum(bool(p.get('parse_error')) for _, p in pairs),
        'coverage': sum(bool(p) for _, p in pairs),
    }


def confidence_intervals(triples, grouped, samples, seed):
    """Resample source groups, paired when a reference prediction is provided."""
    if not triples:
        return {}
    groups = defaultdict(list)
    for truth, pred, ref in triples:
        key = grouped.get(truth['clip_id'], truth['clip_id'])
        groups[key].append((truth, pred, ref))
    blocks = list(groups.values())
    paired = any(ref is not None for _, _, ref in triples)
    scores = defaultdict(list)
    rng = Random(seed)
    headline = ('accuracy', 'decision_accuracy', 'macro_accuracy', 'empty_f1', 'counting_mae', 'latency_mean')
    for _ in range(samples):
        draw = [row for group in rng.choices(blocks, k=len(blocks)) for row in group]
        current = measure([(t, p) for t, p, _ in draw])
        reference = measure([(t, r) for t, _, r in draw]) if paired else {}
        for key in headline:
            if current[key] is not None:
                scores[key].append(current[key])
                if reference.get(key) is not None:
                    scores[f'delta_{key}'].append(current[key] - reference[key])
    intervals = {}
    for key, values in scores.items():
        values.sort()
        last = len(values) - 1
        intervals[key] = [values[round(last * 0.025)], values[round(last * 0.975)]]
    return intervals
