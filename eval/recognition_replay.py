"""Evaluate a dev-selected full-frame Qwen fallback using cached real inference."""
import argparse
from itertools import product

from config import RESULTS, read_json, write_json
from dataset import select_rows
from eval.evaluate import evaluate, load_predictions
from eval.metrics import measure

GATES = (0.25, 0.30, 0.35, 0.40)
CONFIDENCE_CUTOFFS = (0.50, 0.65, 0.80, 0.90, 1.01)


def route(specialist, qwen, evidence, gate, cutoff):
    count = max(sum(box[4] >= gate for box in boxes) for _, boxes in evidence['frames'])
    if not count:
        return {**specialist, 'species': 'none', 'confidence': 'high', 'is_empty': True,
                'animal_count': 0, 'used_qwen': False}
    confidence = specialist['species_probability']
    use_qwen = (confidence is None or confidence < cutoff) and not qwen['parse_error']
    chosen = qwen if use_qwen else specialist
    label = chosen['species'] if chosen['species'] != 'none' else None
    return {**specialist, 'species': label, 'confidence': chosen['confidence'] if label else None,
            'is_empty': False, 'animal_count': count, 'used_qwen': use_qwen}


def omit_timing(report):
    for key in tuple(report):
        if 'latency' in key:
            del report[key]
        elif isinstance(report[key], dict):
            omit_timing(report[key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('dev', 'test'), required=True)
    args = parser.parse_args()
    qwen = load_predictions(RESULTS / 'baseline_qwen_baseline.json')
    specialist = load_predictions(RESULTS / 'improved.json')
    evidence = read_json(RESULTS / 'baseline_det_cache.json')
    config_file = RESULTS / 'recognition_replay_dev_selection.json'
    rows = select_rows(args.split)
    if args.split == 'dev':
        rejection_ref = load_predictions(RESULTS / 'baseline_qwen_p2.json')
        minimum_f1 = measure([(r, rejection_ref[r['clip_id']]) for r in rows])['empty_f1']
        trials = []
        for gate, cutoff in product(GATES, CONFIDENCE_CUTOFFS):
            predictions = {r['clip_id']: route(specialist[r['clip_id']], qwen[r['clip_id']], evidence[r['clip_id']],
                                                gate, cutoff) for r in rows}
            scores = measure([(r, predictions[r['clip_id']]) for r in rows])
            trials.append({'gate': gate, 'cutoff': cutoff, 'species_accuracy': scores['accuracy'],
                           'empty_f1': scores['empty_f1'], 'fallbacks': sum(p['used_qwen'] for p in predictions.values())})
        admissible = [trial for trial in trials if trial['empty_f1'] >= minimum_f1]
        if not admissible:
            raise ValueError('No route matches the dev rejection-enabled Qwen F1')
        selected = max(admissible, key=lambda t: (t['species_accuracy'], t['empty_f1'], -t['fallbacks']))
        write_json(config_file, {'selected': selected, 'min_dev_empty_f1': minimum_f1, 'grid': trials})
    else:
        selected = read_json(config_file)['selected']
    predictions = {r['clip_id']: route(specialist[r['clip_id']], qwen[r['clip_id']], evidence[r['clip_id']],
                                        selected['gate'], selected['cutoff']) for r in rows}
    report = evaluate(rows, predictions, qwen)
    omit_timing(report)
    output = RESULTS / f'recognition_replay_{args.split}.json'
    write_json(output, {'comparison': 'full-frame Qwen fallback; cached inference replay', 'selected': selected,
                        'used_qwen': sum(p['used_qwen'] for p in predictions.values()), 'metrics': report})
    print(output)


if __name__ == '__main__':
    main()
