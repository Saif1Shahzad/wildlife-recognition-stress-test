"""Run and summarize the A0-A7 ablation ladder on dev or test."""
import argparse
import csv
import subprocess
import sys

from config import DOCS, RESULTS, write_json
from dataset import select_rows
from eval.evaluate import evaluate, load_predictions


ABLATIONS = [
    ('A0_qwen_baseline', 'Qwen 7B plain prompt (full frames)', None, 'baseline_qwen_baseline.json'),
    ('A0_qwen_p1', 'Qwen 7B p1 rejection prompt (full frames)', None, 'baseline_qwen_p1.json'),
    ('A0_qwen_p2', 'Qwen 7B p2 morphology prompt (full frames)', None, 'baseline_qwen_p2.json'),
    ('A1_context_qwen', 'Detector gate + Qwen on scene & crops', None, 'context_qwen_{split}.json'),
    ('A2_bioclip', 'Detector gate + sharp crops + BioCLIP',
     ['--classifier', 'bioclip'], 'improved.json'),
    ('A3_speciesnet', 'Detector gate + tight crops + SpeciesNet',
     ['--classifier', 'speciesnet'], 'improved_speciesnet.json'),
    ('A4_hybrid_router', 'Detector gate + ViewpointRouter (SpeciesNet/BioCLIP)',
     ['--classifier', 'hybrid'], 'improved_hybrid.json'),
    ('A5_hybrid_temporal', 'A4 + temporal & static-box empty gate',
     ['--classifier', 'hybrid', '--use-temporal-gate', '--output', 'ablation_a5.json'], 'ablation_a5.json'),
    ('A6_hybrid_sahi_ir', 'A5 + adaptive SAHI + IR CLAHE',
     ['--classifier', 'hybrid', '--use-temporal-gate', '--use-sahi', '--use-ir-enhance', '--output', 'ablation_a6.json'],
     'ablation_a6.json'),
    ('A7_full_system', 'A6 + track merging (full system)',
     ['--classifier', 'hybrid', '--use-temporal-gate', '--use-sahi', '--use-ir-enhance', '--use-track-merge',
      '--output', 'ablation_a7.json'], 'ablation_a7.json'),
]


def fmt_pct(value):
    return '—' if value is None else f'{value * 100:.1f}%'


def fmt_num(value):
    return '—' if value is None else f'{value:.2f}'


def summarize_runs(rows, reference_preds, run_files, allow_partial=False):
    records = []
    for row_id, description, _, template_name in ABLATIONS:
        path = RESULTS / template_name.format(split='test') if '{split}' in template_name else RESULTS / template_name
        path = run_files.get(row_id, path)
        if not path.is_file():
            continue
        preds = load_predictions(path)
        if not any(r['clip_id'] in preds for r in rows):
            continue
        report = evaluate(rows, preds, reference_preds, allow_partial=allow_partial)['overall']
        records.append({
            'id': row_id,
            'configuration': description,
            'coverage': report['coverage'],
            'n': report['n'],
            'accuracy': report['accuracy'],
            'macro_accuracy': report['macro_accuracy'],
            'empty_f1': report['empty_f1'],
            'counting_mae': report['counting_mae'],
            'latency_mean': report['latency_mean'],
            'delta_accuracy_ci95': report['ci95'].get('delta_accuracy'),
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('dev', 'test'), default='test')
    parser.add_argument('--execute', action='store_true', help='Execute missing improved ablation runs before scoring')
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()

    if args.execute:
        for row_id, _, flags, filename in ABLATIONS:
            if flags is None:
                continue
            target = RESULTS / filename
            if not target.is_file():
                cmd = [sys.executable, '-m', 'improved.run_improved', '--split', args.split, *flags]
                print('Running:', ' '.join(cmd), flush=True)
                subprocess.run(cmd, check=True)

    rows = select_rows(args.split)
    ref_path = RESULTS / 'baseline_qwen_baseline.json'
    reference = load_predictions(ref_path) if ref_path.is_file() else None
    run_files = {row_id: RESULTS / tpl.format(split=args.split) for row_id, _, _, tpl in ABLATIONS}
    records = summarize_runs(rows, reference, run_files, allow_partial=args.allow_partial)
    if not records:
        raise FileNotFoundError(f'No prediction files found in {RESULTS} for split={args.split}')

    csv_path = RESULTS / 'ablation_summary.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ['id', 'configuration', 'coverage', 'n', 'accuracy', 'macro_accuracy',
              'empty_f1', 'counting_mae', 'latency_mean', 'delta_accuracy_ci95']
    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    write_json(RESULTS / f'ablation_summary_{args.split}.json', records)
    md_lines = [
        f'# Ablation Summary ({args.split})',
        '',
        '| ID | Configuration | Coverage | Species Acc | Macro Acc | Empty F1 | Count MAE | Latency (s) |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for rec in records:
        md_lines.append(
            f"| `{rec['id']}` | {rec['configuration']} | {rec['coverage']}/{rec['n']} | "
            f"{fmt_pct(rec['accuracy'])} | {fmt_pct(rec['macro_accuracy'])} | "
            f"{fmt_pct(rec['empty_f1'])} | {fmt_num(rec['counting_mae'])} | {fmt_num(rec['latency_mean'])} |"
        )
    md_path = DOCS / 'report_assets' / 'ablation_summary.md'
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    print(csv_path)


if __name__ == '__main__':
    main()
