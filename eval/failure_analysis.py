"""Build baseline diagnostics without using held-out errors to select morphology cues."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from random import Random

from config import DOCS, RESULTS, settings, write_json
from dataset import CLIPS, select_rows
from baseline.frame_sampling import paper_images
from eval.evaluate import load_predictions
from eval.metrics import measure


def failures(rows, predictions):
    confusion = Counter()
    taxonomy = defaultdict(list)
    for truth in rows:
        key = truth['clip_id']
        pred = predictions.get(key)
        if pred is None:
            continue
        if pred.get('parse_error'):
            taxonomy['Parse error'].append(key)
        if truth['is_empty'] and pred.get('is_empty') is False:
            taxonomy['Species predicted on a confirmed empty event'].append(key)
        if not truth['is_empty']:
            if pred.get('is_empty') is True:
                taxonomy['Animal clip rejected as empty'].append(key)
            if pred.get('det_is_empty'):
                taxonomy[f"Detector miss ({truth['category']})"].append(key)
            if pred.get('is_empty') is False and pred.get('species') != truth['species']:
                confusion[truth['species'], pred['species']] += 1
                taxonomy[f"Species mismatch ({truth['category']})"].append(key)
        count = pred.get('animal_count')
        if count is not None and count != truth['animal_count']:
            direction = 'Overcount' if count > truth['animal_count'] else 'Undercount'
            taxonomy[f"{direction} ({truth['category']})"].append(key)
    return confusion, taxonomy


def summary_row(label, metrics):
    keys = ('accuracy', 'empty_rate', 'empty_f1', 'empty_false_positive_rate', 'counting_mae')
    rendered = ['—' if metrics[k] is None else f'{metrics[k]:.3f}' for k in keys]
    return '| ' + ' | '.join([label, f"{metrics['coverage']}/{metrics['n']}", *rendered]) + ' |'


def save_examples(examples, target, truth_map=None, preds_by_prompt=None):
    from PIL import Image, ImageDraw

    directory = target.parent / 'report_assets' / target.stem
    directory.mkdir(parents=True, exist_ok=True)
    for index, (reason, ids) in enumerate(examples, 1):
        prompt_name = reason.split(' / ', 1)[0] if ' / ' in reason else None
        sheet = Image.new('RGB', (936, 36 + 220 * len(ids)), '#161922')
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 10), reason, fill='white')
        for row, clip in enumerate(ids):
            top = 36 + 220 * row
            label_line = clip
            if truth_map and clip in truth_map:
                t = truth_map[clip]
                gt_lbl = 'EMPTY' if t['is_empty'] else t['species']
                label_line += f" | GT: {gt_lbl} (n={t['animal_count']})"
            if preds_by_prompt and prompt_name in preds_by_prompt and clip in preds_by_prompt[prompt_name]:
                p = preds_by_prompt[prompt_name][clip]
                label_line += f" | Pred: {p.get('species')} (n={p.get('animal_count')})"
            draw.text((12, top + 4), label_line, fill='#E2E8F0')
            for column, image in enumerate(paper_images(CLIPS / clip, 3, 300)):
                image.thumbnail((300, 180))
                sheet.paste(image, (12 + 308 * column, top + 24))
        sheet.save(directory / f'{index:03d}.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('dev', 'test'), required=True)
    parser.add_argument('--model', default='qwen')
    parser.add_argument('--prompts', nargs='+', choices=('baseline', 'p1', 'p2'),
                        default=('baseline', 'p1', 'p2'))
    parser.add_argument('--visuals', action='store_true')
    parser.add_argument('--output', type=Path, default=DOCS / 'failure_analysis.md')
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    truth = select_rows(args.split)
    categories = {r['category'] for r in truth}
    rng = Random(settings()['seed'])
    evidence = {}
    preds_by_prompt = {}
    examples = []
    sections = [f'# Baseline failure analysis — {args.split}',
                'Example IDs are drawn without replacement from each sorted bucket with the configured seed. '
                'Diagnostic categories describe observed outcomes. Counting errors require clip review to identify their cause.']
    for prompt in args.prompts:
        path = RESULTS / f'baseline_{args.model}_{prompt}.json'
        if not path.exists():
            continue
        preds = load_predictions(path)
        preds_by_prompt[prompt] = preds
        missing = sum(row['clip_id'] not in preds for row in truth)
        if missing and not args.allow_partial:
            raise ValueError(f'{prompt} is missing {missing} predictions for {args.split}')
        if not any(row['clip_id'] in preds for row in truth):
            continue
        confusions, taxonomy = failures(truth, preds)
        evidence[prompt] = {
            'confusions': [[a, b, n] for (a, b), n in confusions.most_common()],
            'failure_counts': {reason: len(ids) for reason, ids in taxonomy.items()},
            'detector_miss_rate': {},
        }
        table = ['| Subset | Coverage | Species accuracy | Empty rate | Empty F1 | Empty false positives | Count MAE |',
                 '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
        table.append(summary_row('Overall', measure([(row, preds.get(row['clip_id'], {})) for row in truth])))
        for cat in sorted(categories):
            subset = [r for r in truth if r['category'] == cat]
            table.append(summary_row(cat, measure([(r, preds.get(r['clip_id'], {})) for r in subset])))
            observed = [preds[r['clip_id']] for r in subset if not r['is_empty'] and r['clip_id'] in preds]
            evidence[prompt]['detector_miss_rate'][cat] = (sum(p['det_is_empty'] for p in observed) / len(observed)
                                                          if observed else None)
        for kind in sorted({r['stress_type'] for r in truth if 'stress_type' in r}):
            variants = [r for r in truth if r.get('stress_type') == kind]
            parents = {r['parent_clip'] for r in variants}
            for name, subset in ((kind, variants), (f'{kind} clean sources', [r for r in truth if r['clip_id'] in parents])):
                table.append(summary_row(name, measure([(r, preds.get(r['clip_id'], {})) for r in subset])))
        samples = [(reason, rng.sample(sorted(ids), min(2, len(ids)))) for reason, ids in sorted(taxonomy.items())]
        sections.extend([f'## {prompt}', '\n'.join(table), '### Most frequent species confusions',
                         '\n'.join(f'- {actual} → {guess} ({count})' for (actual, guess), count in confusions.most_common(10))
                         or 'No species confusion was observed in the available predictions.',
                         '### Detector miss rate on observed animal clips',
                         '\n'.join(f'- {name} {rate:.1%}' for name, rate in evidence[prompt]['detector_miss_rate'].items()
                                   if rate is not None),
                         '### Failure groups and sampled clip IDs', '\n'.join(
                             f'- {reason} ({len(taxonomy[reason])}): {", ".join(ids)}' for reason, ids in samples)
                         or 'No failure was recorded.'])
        examples.extend((f'{prompt} / {reason}', ids) for reason, ids in samples)
    if not evidence:
        raise ValueError(f'No {args.model} predictions found for {args.split}')
    args.output.write_text('\n\n'.join(sections) + '\n', encoding='utf-8')
    write_json(RESULTS / f'failure_evidence_{args.model}_{args.split}.json', evidence)
    confusion_path = RESULTS / f'confusions_{args.model}_{args.split}.csv'
    with confusion_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['prompt', 'actual', 'predicted', 'count'])
        for name, report in evidence.items():
            writer.writerows([name, *pair] for pair in report['confusions'])
    if args.visuals:
        truth_map = {row['clip_id']: row for row in truth}
        save_examples(examples, args.output, truth_map=truth_map, preds_by_prompt=preds_by_prompt)
    print(args.output)


if __name__ == '__main__':
    main()
