"""Run multiple clips, isolate input failures, and report optional reference metrics."""
import csv
import logging
from pathlib import Path

import gradio as gr

from app.session import register, workspace
from app.showcase import showcase_batch_payload
from common.inference import analyze
from common.labels import SPECIESNET_PRESET, active_vocabulary
from common.model_manager import MODELS
from common.video_io import MEDIA_TYPES
from config import settings, write_json
from eval.metrics import measure
from improved.infer import Options
from improved.speciesnet_classifier import MODEL_DIR

HEADERS = ['Input', 'Pipeline', 'Species', 'Count', 'Empty', 'Seconds', 'Status']


def read_truth(path):
    if not path:
        return {}
    with Path(path).open(newline='', encoding='utf-8-sig') as handle:
        source = csv.DictReader(handle)
        columns = {'clip_id', 'species', 'animal_count', 'is_empty'}
        if not columns <= set(source.fieldnames or []):
            raise ValueError('Ground truth CSV needs clip_id, species, animal_count, and is_empty columns.')
        result = {}
        for row in source:
            empty = row['is_empty'].strip().lower()
            count = int(row['animal_count'])
            if empty not in {'0', '1', 'true', 'false'} or not row['clip_id'] or count < 0:
                raise ValueError('Ground truth has an invalid clip ID, count, or empty flag.')
            result[row['clip_id']] = {**row, 'is_empty': empty in {'1', 'true'}, 'animal_count': count}
        return result


def batch_metrics(entries, truth):
    matching = {}
    for prediction in entries:
        name = prediction['clip_name']
        if name in truth:
            matching.setdefault(prediction['pipeline'], []).append((truth[name], prediction))
    return {pipeline: measure(pairs) for pipeline, pairs in matching.items()}


def batch_process(paths, compare, options, progress, full_speciesnet=False):
    rows, entries = [], []
    vocab = active_vocabulary(SPECIESNET_PRESET if full_speciesnet else 'Dataset species')
    for index, path in enumerate(paths):
        try:
            outputs = analyze(path, vocab, pipeline='compare' if compare else 'improved', options=options,
                              progress=lambda value, message: progress((index + value) / len(paths), f'{index + 1}/{len(paths)} · {message}'))
            for result, _, _ in outputs:
                entries.append({**result.to_json(), 'latency_seconds': result.timings['total']})
                rows.append([result.clip_name, result.pipeline, result.species, result.animal_count,
                             result.is_empty, round(result.timings['total'], 3), 'Person flagged' if result.flags['person_detected'] else 'OK'])
        except Exception as error:
            logging.exception('Batch clip failed')
            message = str(error) if isinstance(error, ValueError) else 'Analysis failed. See Details for the local log.'
            rows.append([Path(path).name, '', '', None, None, None, message])
    return rows, entries


def run_batch(files, path, truth_upload, compare, request: gr.Request, progress=gr.Progress(), full_speciesnet=False):
    try:
        candidates = list(files or [])
        folder = Path(path.strip()).expanduser() if path.strip() else None
        if folder is not None:
            if not folder.is_dir():
                raise ValueError('Enter an existing local folder.')
            candidates.extend(sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in MEDIA_TYPES))
        paths = list(dict.fromkeys(Path(p).resolve() for p in candidates))
        if not paths:
            raise ValueError('Upload files or enter a local folder containing media.')
        truth = read_truth(truth_upload or (folder / 'ground_truth.csv' if folder and (folder / 'ground_truth.csv').exists() else None))
        output = workspace(request, [*(files or []), *([truth_upload] if truth_upload else [])])
        options = Options.from_config(settings(), classifier='speciesnet' if (MODEL_DIR/'info.json').is_file() else 'bioclip')
        rows, entries = batch_process(paths, compare, options, lambda value, message: progress(value, desc=message),
                                      full_speciesnet=full_speciesnet)
        report = batch_metrics(entries, truth)
        table, data = output / 'batch.csv', output / 'batch.json'
        with table.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(HEADERS)
            writer.writerows(rows)
        write_json(data, {'predictions': entries, 'rows': rows, 'metrics': report})
        return rows, report or {'status': 'No predictions matched the supplied ground truth.'}, str(table), str(data), MODELS.status()
    except ValueError as error:
        logging.exception('Batch rejected input')
        raise gr.Error(str(error)) from None
    except Exception:
        logging.exception('Batch failed')
        raise gr.Error('Batch failed. See Details for the local diagnostic log.') from None


def attach(tab, status):
    init_rows, init_metrics, init_csv, init_json = showcase_batch_payload()
    with tab:
        gr.HTML(
            '<div class="info-banner"><strong>Batch Evaluation &amp; Parity Metrics</strong> · '
            'Pre-loaded with the 6-clip Study 2 comparison batch (`12` runs across Qwen 7B vs. A3b SpeciesNet). '
            'Upload new clips or point to a local folder with optional <code>ground_truth.csv</code> '
            '(<code>clip_id,species,animal_count,is_empty</code>) to score custom batches.</div>'
        )
        with gr.Row(elem_classes=['workspace-grid']):
            files = gr.File(label='Upload clips and images', file_count='multiple', file_types=sorted(MEDIA_TYPES))
            with gr.Column(elem_classes=['control-panel']):
                path = gr.Textbox(label='Local folder path', placeholder='C:/path/to/clips or /path/to/your/clips')
                compare = gr.Checkbox(False, label='Also run the Qwen 7B baseline')
                full_speciesnet = gr.Checkbox(False, label=SPECIESNET_PRESET, visible=(MODEL_DIR / 'info.json').is_file(),
                                              info='Use native labels in the truth CSV when scoring SpeciesNet.')
                truth = gr.File(label='Ground truth CSV (optional)', file_types=['.csv'])
        with gr.Row():
            run = gr.Button('Run batch', variant='primary')
            load_sample = gr.Button('Load verified Study 2 sample batch', size='sm')
        table = gr.Dataframe(value=init_rows, headers=HEADERS, interactive=False)
        with gr.Row():
            csv_file = gr.File(value=init_csv, label='Download CSV', interactive=False)
            json_file = gr.File(value=init_json, label='Download JSON', interactive=False)
        metrics = gr.JSON(value=init_metrics, label='Metrics on matching ground-truth clips')

        def remember(paths, request: gr.Request):
            register(request, paths)

        def remember_truth(file, request: gr.Request):
            register(request, [file] if file else [])

        load_sample.click(showcase_batch_payload, outputs=[table, metrics, csv_file, json_file], queue=False)
        files.upload(remember, files, None, queue=False)
        truth.upload(remember_truth, truth, None, queue=False)
        run.click(run_batch, [files, path, truth, compare, full_speciesnet], [table, metrics, csv_file, json_file, status],
                  concurrency_id='local-inference', api_name='batch')
