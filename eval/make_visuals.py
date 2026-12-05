"""Export side-by-side baseline vs. improved visual grids with transparent selection rules."""
import argparse
from pathlib import Path
from random import Random

from baseline.frame_sampling import paper_images
from config import DOCS, RESULTS, settings
from dataset import CLIPS, select_rows
from eval.evaluate import load_predictions


def score_clip(truth, pred):
    if not pred:
        return 0
    if truth['is_empty']:
        return int(pred.get('is_empty') is True)
    return int(pred.get('is_empty') is False and pred.get('species') == truth['species'])


def select_cases(rows, baseline_preds, improved_preds, seed=42, limit_improve=6, limit_regress=6, limit_random=6):
    """Select improvements, regressions, and seeded random clips deterministically."""
    paired = []
    for row in rows:
        cid = row['clip_id']
        if cid not in baseline_preds or cid not in improved_preds:
            continue
        b_ok = score_clip(row, baseline_preds[cid])
        i_ok = score_clip(row, improved_preds[cid])
        b_err = abs(row['animal_count'] - (baseline_preds[cid].get('animal_count') or 0))
        i_err = abs(row['animal_count'] - (improved_preds[cid].get('animal_count') or 0))
        gain = (i_ok - b_ok) * 10 + (b_err - i_err)
        paired.append((gain, cid, row, baseline_preds[cid], improved_preds[cid]))

    improvements = sorted([item for item in paired if item[0] > 0], key=lambda x: (-x[0], x[1]))[:limit_improve]
    regressions = sorted([item for item in paired if item[0] < 0], key=lambda x: (x[0], x[1]))[:limit_regress]
    rng = Random(seed)
    pool = sorted(paired, key=lambda x: x[1])
    random_sample = rng.sample(pool, min(limit_random, len(pool))) if pool else []
    return {'improvements': improvements, 'regressions': regressions, 'random': random_sample}


def render_grid(title, items, output_path, clip_dir=CLIPS):
    from PIL import Image, ImageDraw

    if not items:
        return None
    row_h = 230
    sheet = Image.new('RGB', (960, 44 + row_h * len(items)), '#0F172A')
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 12), title, fill='#F8FAFC')
    for row_idx, (_, cid, truth, base, imp) in enumerate(items):
        top = 44 + row_idx * row_h
        gt_txt = f"GT: {'EMPTY' if truth['is_empty'] else truth['species']} (n={truth['animal_count']}, {truth['category']})"
        b_txt = f"Base: {base.get('species')} (n={base.get('animal_count')})"
        i_txt = f"Imp: {imp.get('species')} (n={imp.get('animal_count')})"
        draw.text((14, top + 2), f'{cid}  |  {gt_txt}', fill='#38BDF8')
        draw.text((14, top + 18), f'{b_txt}   -->   {i_txt}', fill='#34D399' if score_clip(truth, imp) >= score_clip(truth, base) else '#FB7185')
        for col_idx, image in enumerate(paper_images(clip_dir / cid, 3, 300)):
            image.thumbnail((300, 175))
            sheet.paste(image, (14 + 312 * col_idx, top + 38))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return output_path


def write_selection_doc(groups, output_dir, seed):
    lines = [
        '# Visual Comparison Selection Rules',
        '',
        f'Seed: `{seed}`.',
        '- **Improvements**: top clips ranked by `(improved_correct - baseline_correct)*10 + (baseline_count_err - improved_count_err)`.',
        '- **Regressions**: worst clips with negative gain score (where improved performed worse than baseline).',
        '- **Random**: uniform seeded sample without replacement over all paired clips.',
        '',
    ]
    for group_name, items in groups.items():
        lines.append(f'## {group_name.title()} ({len(items)})')
        for gain, cid, truth, base, imp in items:
            lines.append(
                f"- `{cid}` ({truth['category']}): GT=`{truth['species']}` (n={truth['animal_count']}) | "
                f"Baseline=`{base.get('species')}` (n={base.get('animal_count')}) | "
                f"Improved=`{imp.get('species')}` (n={imp.get('animal_count')}) | gain={gain}"
            )
        lines.append('')
    (output_dir / 'SELECTION.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=RESULTS / 'baseline_qwen_baseline.json')
    parser.add_argument('--improved', type=Path, default=RESULTS / 'improved_speciesnet.json')
    parser.add_argument('--split', choices=('dev', 'test'), default='test')
    parser.add_argument('--output-dir', type=Path, default=RESULTS / 'visuals')
    args = parser.parse_args()

    seed = settings()['seed']
    rows = select_rows(args.split)
    groups = select_cases(rows, load_predictions(args.baseline), load_predictions(args.improved), seed=seed)
    for name, items in groups.items():
        render_grid(f'{args.split.upper()} — {name.title()} (Baseline vs Improved)',
                    items, args.output_dir / f'{name}.png')
        render_grid(f'{args.split.upper()} — {name.title()} (Baseline vs Improved)',
                    items, DOCS / 'report_assets' / 'comparisons' / f'{name}.png')
    write_selection_doc(groups, args.output_dir, seed)
    write_selection_doc(groups, DOCS / 'report_assets' / 'comparisons', seed)
    print(args.output_dir)


if __name__ == '__main__':
    main()
