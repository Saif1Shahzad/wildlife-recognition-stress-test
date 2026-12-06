"""Read benchmark evidence and run selected dataset clips through the live engine."""
import csv
from datetime import datetime
import logging

import gradio as gr

from app.showcase import study2_ablation_rows, visual_gallery_items
from common.inference import analyze
from common.labels import active_vocabulary
from config import DOCS, RESULTS, read_json
from dataset import CLIPS, select_rows


def source(path):
    date = datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec='seconds')
    return f'{path.name} · {date}'


def benchmark():
    matched = RESULTS / 'speciesnet_qwen_test.json'
    path = (matched if matched.is_file() else RESULTS / 'paired_test.json')
    if not path.is_file():
        return [], 'Run the evaluation first.'
    data = read_json(path)
    values = []
    for name, row in data.items():
        def percent(value):
            return '—' if value is None else f'{value:.1%}'

        values.append([name, row['n'], percent(row['reference']['accuracy']), percent(row['accuracy']),
                       percent(row['empty_f1']), round(row['counting_mae'], 2), round(row['latency_mean'], 2)])
    return values, f'Recorded benchmark · {source(path)}'


def candidates(category, split):
    return [r['clip_id'] for r in select_rows(split) if category == 'All' or r['category'] == category]


def cached(clip, split):
    rows = {r['clip_id']: r for r in select_rows(split)}
    if clip not in rows:
        return {}, {}, {}
    outputs = []
    for name in ('baseline_qwen_baseline.json', 'improved_speciesnet.json'):
        path = RESULTS / name
        record = read_json(path)['predictions'].get(clip) if path.is_file() else None
        outputs.append({'source': f'cached result (from eval run, {source(path)})', 'prediction': record}
                       if record else {'status': 'Run the evaluation first.'})
    return rows[clip], *outputs


def failures():
    paths = [RESULTS / x for x in ('baseline_qwen_baseline.json', 'improved_speciesnet.json')]
    if not all(path.is_file() for path in paths):
        return [], []
    baseline, improved = [read_json(path)['predictions'] for path in paths]
    gains, losses = [], []
    for row in select_rows('test'):
        i = row['clip_id']
        b, a = baseline.get(i), improved.get(i)
        if not b or not a:
            continue
        if a['species'] == row['species'] and b['species'] != row['species']:
            gains.append([i, row['species'], b['species'], a['species']])
        if a['species'] != row['species']:
            losses.append([i, row['species'], b['species'], a['species']])
    return gains, losses


def rerun(clip, split, progress=gr.Progress()):
    if clip not in candidates('All', split):
        raise gr.Error('Select a clip from this split first.')
    clip_path = CLIPS / clip
    if not clip_path.is_file():
        truth_row, base_rec, imp_rec = cached(clip, split)
        gr.Info(f"Raw video '{clip}' is not in data/clips/. Showing verified cached prediction instead.")
        return {
            'source': 'Verified cached evaluation record (raw video not in local data/clips/)',
            'ground_truth': truth_row,
            'cached_baseline': base_rec.get('prediction', base_rec),
            'cached_improved': imp_rec.get('prediction', imp_rec),
            'fetch_hint': 'Run `python -m scripts.fetch_public_confirmatory` or place SA-FARI .mp4 clips in data/clips/ to run live.',
        }
    try:
        r = analyze(clip_path, active_vocabulary(), progress=lambda value, message: progress(value, desc=message))[0][0]
        return {'source': 'Live inference', 'prediction': r.to_json()}
    except Exception:
        logging.exception('Dataset rerun failed')
        raise gr.Error('Live inference failed. Check the local model cache and the diagnostic log.') from None


def attach(tab):
    with tab:
        initial, evidence = benchmark()
        gr.Markdown(f'### Study 1 · Held-Out Benchmark (`218` Clips)\n{evidence}')
        gr.Dataframe(value=initial, headers=['Category', 'Clips', 'Qwen Acc', 'Improved Acc', 'Empty F1',
                                            'Count MAE', 'Sec / clip'], interactive=False)
        ab_headers, ab_rows, ab_caption = study2_ablation_rows()
        with gr.Accordion('Study 2 · Confirmatory A0–A7 Ablation Ladder (RTX PRO 6000, n=130)', open=True):
            gr.Markdown(ab_caption)
            gr.Dataframe(value=ab_rows, headers=ab_headers, interactive=False)
        gallery_items = visual_gallery_items()
        with gr.Accordion('Visual Comparisons & Report Figures', open=True):
            gr.Gallery(value=gallery_items, label='Before/After Plates & Benchmark Charts', columns=3, height=360)
        gr.Markdown('### Dataset Clip Inspector (Study 1 Manifest & Cached Predictions)')
        categories = ['All', *sorted({r['category'] for r in select_rows('all')})]
        test_clips = candidates('All', 'test')
        default_clip = test_clips[0] if test_clips else None
        init_truth, init_base, init_imp = cached(default_clip, 'test') if default_clip else ({}, {}, {})
        with gr.Row():
            category = gr.Dropdown(categories, value='All', label='Category')
            split = gr.Dropdown(['test', 'dev', 'all'], value='test', label='Split')
            clip = gr.Dropdown(test_clips, value=default_clip, label='Clip')
        with gr.Row():
            truth = gr.JSON(value=init_truth, label='Ground truth')
            baseline = gr.JSON(value=init_base, label='Cached Qwen')
            improved = gr.JSON(value=init_imp, label='Cached improved')
        run = gr.Button('Re-run improved live', variant='primary')
        current = gr.JSON(value={'status': 'Select any clip above to inspect cached predictions, or click Re-run when data/clips/ is populated.'},
                          label='Live result')
        gains, losses = failures()
        with gr.Accordion('Known baseline failures corrected by the improved pipeline', open=False):
            gr.Dataframe(gains, headers=['Clip', 'Truth', 'Baseline', 'Improved'], interactive=False)
        with gr.Accordion('Known improved-system failures', open=False):
            gr.Dataframe(losses, headers=['Clip', 'Truth', 'Baseline', 'Improved'], interactive=False)
        with gr.Accordion('Failure analysis report', open=False):
            path = DOCS / 'failure_analysis.md'
            gr.Markdown(f'{source(path)}\n\n{path.read_text(encoding="utf-8")}' if path.is_file() else 'Run the failure analysis first.')
        for control in (category, split):
            control.change(lambda cat, name: gr.update(choices=candidates(cat, name), value=None),
                           [category, split], clip, queue=False)
        clip.change(cached, [clip, split], [truth, baseline, improved], queue=False)
        run.click(rerun, [clip, split], current, concurrency_id='local-inference', api_name='rerun_dataset')
