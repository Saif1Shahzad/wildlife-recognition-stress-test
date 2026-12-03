"""Run the deadline MVP with one dev-selected held-out Qwen comparator."""
import subprocess
import sys

from config import CONFIGS, RESULTS, settings, write_json
from dataset import select_rows
from eval.evaluate import load_predictions
from eval.metrics import measure
from scripts.run_dev import run, worklog


def main():
    if not (CONFIGS / 'p2_cues.json').is_file():
        raise FileNotFoundError('Freeze p2 cues from the completed development error analysis first')
    dev = select_rows('dev')
    if not dev:
        raise ValueError('Expected a populated development split')
    for name in ('baseline', 'p1'):
        predictions = load_predictions(RESULTS / f'baseline_qwen_{name}.json')
        if any(row['clip_id'] not in predictions for row in dev):
            raise ValueError(f'Incomplete development predictions for {name}')
    worklog('Started submission MVP. Select one held-out Qwen comparator by dev species accuracy, breaking ties by empty F1.')
    with (RESULTS / 'submission_tuning.log').open('a') as tuning_log:
        tuning = None
        if 'tuned' not in settings():
            tuning = subprocess.Popen([sys.executable, '-m', 'eval.tune_thresholds'], stdout=tuning_log,
                                      stderr=subprocess.STDOUT)
        try:
            run('baseline.run_baseline', '--model', 'qwen', '--prompt', 'p2', '--split', 'dev', '--limit', '5')
            smoke = load_predictions(RESULTS / 'baseline_qwen_p2.json')
            checked = [smoke[row['clip_id']] for row in dev[:5]]
            failures = sum(bool(row['parse_error']) for row in checked)
            print(f'Frozen p2 smoke: {failures}/{len(checked)} parse errors; '
                  f'peak {max((row["peak_memory_gb"] or 0) for row in checked):.2f} GB', flush=True)
            if failures == len(checked):
                raise ValueError('Every p2 smoke output failed to parse')
            run('baseline.run_baseline', '--model', 'qwen', '--prompt', 'p2', '--split', 'dev')
            run('eval.failure_analysis', '--model', 'qwen', '--split', 'dev', '--visuals')
        finally:
            if tuning is not None and tuning.wait():
                raise RuntimeError('Development tuning failed. See results/submission_tuning.log')
    scores = {}
    for name in ('baseline', 'p1', 'p2'):
        predictions = load_predictions(RESULTS / f'baseline_qwen_{name}.json')
        scores[name] = measure([(row, predictions[row['clip_id']]) for row in dev])
    prompt = max(scores, key=lambda name: (scores[name]['accuracy'], scores[name]['empty_f1']))
    write_json(RESULTS / 'submission_dev_selection.json',
               {'prompt': prompt, 'criterion': 'development species accuracy, then empty-rejection F1', 'scores': scores})
    print(f'Selected {prompt} as the held-out comparator using development results.', flush=True)
    worklog(f'Completed dev tuning and selected Qwen {prompt} for the held-out submission comparison.')
    run('improved.run_improved', '--split', 'dev', '--limit', '5')
    run('improved.run_improved', '--split', 'dev')
    run('baseline.run_baseline', '--model', 'qwen', '--prompt', prompt, '--split', 'test', '--limit', '5')
    run('baseline.run_baseline', '--model', 'qwen', '--prompt', prompt, '--split', 'test')
    run('improved.run_improved', '--split', 'test', '--limit', '5')
    run('improved.run_improved', '--split', 'test')
    run('eval.evaluate', 'results/improved.json', '--reference', f'results/baseline_qwen_{prompt}.json',
        '--split', 'test', '--output', 'results/paired_test.json')
    worklog('Completed the held-out MVP comparison and wrote results/paired_test.json and CSV.')


if __name__ == '__main__':
    main()
