"""Tune the cropped Qwen fallback on dev and score frozen settings on test."""
import argparse

from config import RESULTS, read_json, settings, write_json
from dataset import select_rows
from eval.evaluate import evaluate, load_predictions
from eval.metrics import measure
from improved.vlm_fallback import predict_from_evidence

CUTOFFS = (0.0, 0.35, 0.50, 0.65, 0.80, 0.90, 1.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('dev', 'test'), required=True)
    args = parser.parse_args()
    rows = select_rows(args.split)
    evidence = read_json(RESULTS / f'crop_fallback_evidence_{args.split}.json')['clips']
    missing = [row['clip_id'] for row in rows if row['clip_id'] not in evidence]
    if missing:
        raise ValueError(f'{len(missing)} clips need inference first')
    qwen = load_predictions(RESULTS / 'baseline_qwen_baseline.json')
    confidence = settings()['tuned']['confidence_threshold']
    selection = RESULTS / 'crop_fallback_dev_selection.json'
    if args.split == 'dev':
        trials = []
        for cutoff in CUTOFFS:
            scored = [predict_from_evidence(evidence[r['clip_id']], cutoff, confidence) for r in rows]
            summary = measure(list(zip(rows, scored)))
            trials.append({'cutoff': cutoff, 'accuracy': summary['accuracy'], 'empty_f1': summary['empty_f1'],
                           'calls': sum(p['qwen_calls'] for p in scored)})
        chosen = max(trials, key=lambda t: (t['accuracy'], -t['calls']))
        baseline = measure([(r, qwen[r['clip_id']]) for r in rows])
        write_json(selection, {**chosen, 'trials': trials, 'reference_accuracy': baseline['accuracy'],
                               'better_than_dev_qwen': chosen['accuracy'] > baseline['accuracy']})
    else:
        chosen = read_json(selection)
    predictions = {r['clip_id']: predict_from_evidence(evidence[r['clip_id']], chosen['cutoff'], confidence)
                   for r in rows}
    result = evaluate(rows, predictions, qwen)
    output = RESULTS / f'crop_fallback_{args.split}.json'
    write_json(output, {'cutoff': chosen['cutoff'], 'qwen_calls': sum(p['qwen_calls'] for p in predictions.values()),
                        'metrics': result})
    print(output, flush=True)


if __name__ == '__main__':
    main()
