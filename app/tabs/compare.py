"""Display live baseline and detector-first predictions side by side."""
import logging

import gradio as gr

from app.rendering import media_files, result_download, track_table, verdict
from app.session import register, workspace
from app.tabs.analyze import TRACK_COLUMNS
from common.inference import analyze
from common.labels import active_vocabulary
from common.model_manager import MODELS
from common.video_io import MEDIA_TYPES
from config import settings
from improved.infer import Options
from improved.speciesnet_classifier import MODEL_DIR


def run_compare(path, prompt, custom, expected_species, expected_count, request: gr.Request, progress=gr.Progress()):
    if not path:
        raise gr.Error('Upload a video or image to compare.')
    try:
        vocabulary = active_vocabulary('Custom', custom) if custom.strip() else active_vocabulary()
        classifier = 'speciesnet' if not custom.strip() and (MODEL_DIR / 'info.json').is_file() else 'bioclip'
        options = Options.from_config(settings(), classifier=classifier)
        folder = workspace(request, [path])
        pair = analyze(path, vocabulary, 'compare', prompt, options,
                       progress=lambda value, message: progress(value, desc=message))
        result = []
        for index, (output, scan, _) in enumerate(pair):
            sub = folder / str(index)
            sub.mkdir()
            still, video, _ = media_files(output, scan, sub)
            result.extend((verdict(output, expected_species, expected_count), still, video, track_table(output),
                           [[key.replace('_', ' ').title(), round(seconds, 3)] for key, seconds in output.timings.items()],
                           result_download(output, sub)))
        baseline, improved = [item[0] for item in pair]
        notes = []
        if baseline.is_empty is False and improved.is_empty is True:
            notes.append('Qwen chose a species while the detector gate returned EMPTY. Verify against ground truth.')
        if baseline.species != improved.species:
            notes.append('Species decisions differ.')
        if baseline.animal_count != improved.animal_count:
            notes.append('The pipelines returned different counts.')
        return (*result, ' '.join(notes) or 'The two pipelines agree on species and count.', MODELS.status())
    except ValueError as error:
        logging.exception('Compare rejected input')
        raise gr.Error(str(error)) from None
    except Exception:
        logging.exception('Compare failed')
        raise gr.Error('Comparison failed. See Details for the local diagnostic log.') from None


def panel(title):
    with gr.Column(min_width=320):
        gr.Markdown(f'### {title}')
        answer = gr.HTML('<section class="verdict"><p>Waiting for a comparison.</p></section>')
        still = gr.Image(label='Annotated frame', interactive=False, height=245)
        with gr.Accordion('Sampled video, tracks and timings', open=False):
            video = gr.Video(label='Annotated sampled frames', interactive=False)
            tracks = gr.Dataframe(headers=TRACK_COLUMNS, interactive=False)
            timings = gr.Dataframe(headers=['Stage', 'Seconds'], interactive=False)
        file = gr.File(label='Result JSON', interactive=False)
    return [answer, still, video, tracks, timings, file]


def attach(tab, status):
    with tab:
        with gr.Row(equal_height=False):
            path = gr.File(label='Video or image', file_types=sorted(MEDIA_TYPES))
            prompt = gr.Dropdown(['baseline', 'p1', 'p2'], value='baseline', label='Qwen 7B prompt')
        with gr.Accordion('Shared vocabulary and expected result', open=False):
            custom = gr.Textbox(label='Custom vocabulary', placeholder='One species per line. Leave blank for dataset labels.', lines=3)
            with gr.Row():
                expected_species = gr.Textbox(label='Expected species')
                expected_count = gr.Number(label='Expected count', minimum=0, precision=0)
        gr.Markdown('Qwen predicts species from full frames. The baseline count comes from MegaDetector and ByteTrack.')
        run = gr.Button('Run both pipelines', variant='primary')
        summary = gr.Markdown()
        with gr.Row(equal_height=False):
            baseline = panel('Paper baseline')
            improved = panel('Improved pipeline')

        def remember(file, request: gr.Request):
            register(request, [file] if file else [])

        path.upload(remember, path, None, queue=False)
        run.click(run_compare, [path, prompt, custom, expected_species, expected_count],
                  [*baseline, *improved, summary, status], concurrency_id='local-inference', api_name='compare')
