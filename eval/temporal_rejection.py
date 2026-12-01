"""Test whether sustained detection evidence reduces false empty decisions."""
import argparse
from itertools import product

from config import RESULTS, read_json, write_json
from dataset import select_rows
from eval.evaluate import evaluate, load_predictions
from eval.metrics import measure
from eval.recognition_replay import CONFIDENCE_CUTOFFS, GATES, omit_timing, route


def detect_support(evidence, gate, hits):
    # A strong single frame can still contain a brief or partially visible animal.
    scores = [max((box[4] for box in boxes), default=0) for _, boxes in evidence['frames']]
    return max(scores, default=0) >= 0.55 or sum(score >= gate for score in scores) >= hits


def temporal_route(specialist, qwen, evidence, gate, hits, cutoff):
    prediction = route(specialist, qwen, evidence, gate, cutoff)
    if not detect_support(evidence, gate, hits):
        prediction.update(species='none', confidence='high', is_empty=True, animal_count=0, used_qwen=False)
    return prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('dev', 'test'), required=True)
    args = parser.parse_args()
    rows = select_rows(args.split)
    specialist = load_predictions(RESULTS / 'improved.json')
    qwen = load_predictions(RESULTS / 'baseline_qwen_baseline.json')
    detections = read_json(RESULTS / 'baseline_det_cache.json')
    selection_file = RESULTS / 'temporal_rejection_dev_selection.json'

    def predict(gate, hits, cutoff):
        return {r['clip_id']: temporal_route(specialist[r['clip_id']], qwen[r['clip_id']], detections[r['clip_id']],
                                             gate, hits, cutoff) for r in rows}

    if args.split == 'dev':
        trials = []
        for gate, hits, cutoff in product(GATES, (2, 3, 4), CONFIDENCE_CUTOFFS):
            predictions = predict(gate, hits, cutoff)
            scores = measure([(r, predictions[r['clip_id']]) for r in rows])
            trials.append({'gate': gate, 'hits': hits, 'cutoff': cutoff, 'species_accuracy': scores['accuracy'],
                           'empty_f1': scores['empty_f1'], 'decision_accuracy': scores['decision_accuracy']})
        target = read_json(RESULTS / 'recognition_replay_dev_selection.json')['min_dev_empty_f1']
        admissible = [trial for trial in trials if trial['empty_f1'] >= target]
        chosen = max(admissible, key=lambda trial: (trial['species_accuracy'], trial['empty_f1']))
        write_json(selection_file, {'selected': chosen, 'trials': trials})
    else:
        chosen = read_json(selection_file)['selected']
    predictions = predict(chosen['gate'], chosen['hits'], chosen['cutoff'])
    metrics = evaluate(rows, predictions, qwen)
    omit_timing(metrics)
    output = RESULTS / f'temporal_rejection_{args.split}.json'
    write_json(output, {'selected': chosen, 'metrics': metrics,
                        'qwen_calls_replayed': sum(pred['used_qwen'] for pred in predictions.values())})
    print(output)


if __name__ == '__main__':
    main()
