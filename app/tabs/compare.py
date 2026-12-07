"""Display live baseline and detector-first predictions side by side."""
import logging

import gradio as gr

from app.rendering import media_files, result_download, track_table, verdict
from app.session import register, workspace
from app.showcase import case_choices, showcase_compare_payload
from app.tabs.analyze import TRACK_COLUMNS
from common.inference import analyze
from common.labels import SPECIESNET_PRESET, active_vocabulary
from common.model_manager import MODELS
from common.video_io import MEDIA_TYPES
from config import settings
from improved.infer import Options
from improved.speciesnet_classifier import MODEL_DIR


def run_compare(path, prompt, custom, expected_species, expected_count, request: gr.Request, progress=gr.Progress(),
                full_speciesnet=False):
    if not path:
        raise gr.Error('Upload a video or image to compare.')
    try:
        if full_speciesnet and custom.strip():
            raise ValueError('Choose either the full SpeciesNet vocabulary or a custom vocabulary for BioCLIP.')
        preset = SPECIESNET_PRESET if full_speciesnet else 'Custom' if custom.strip() else 'Dataset species'
        vocabulary = active_vocabulary(preset, custom)
        classifier = 'speciesnet' if preset != 'Custom' and (MODEL_DIR / 'info.json').is_file() else 'bioclip'
        options = Options.from_config(settings(), classifier=classifier)
        folder = workspace(request, [path])
        pair = analyze(path, vocabulary, 'compare', prompt, options,
                       progress=lambda value, message: progress(value, desc=message))
        result = []
        for index, (output, scan, _) in enumerate(pair):
            sub = folder / str(index)
            sub.mkdir()
            still, video, _ = media_files(output, scan, sub, path)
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
        if full_speciesnet:
            notes.append('Qwen used dataset labels. SpeciesNet used its full native vocabulary.')
        return (*result, ' '.join(notes) or 'The two pipelines agree on species and count.', MODELS.status())
    except ValueError as error:
        logging.exception('Compare rejected input')
        raise gr.Error(str(error)) from None
    except Exception:
        logging.exception('Compare failed')
        raise gr.Error('Comparison failed. See Details for the local diagnostic log.') from None


def panel(title, initial):
    init_answer, init_still, init_video, init_tracks, init_timings, init_file = initial
    with gr.Column(min_width=320, elem_classes=['control-panel']):
        gr.Markdown(f'### {title}')
        answer = gr.HTML(init_answer)
        still = gr.Image(value=init_still, label='Annotated frame', interactive=False, height=265)
        with gr.Accordion('Video preview, tracks and timings', open=True):
            video = gr.Video(value=init_video, label='Annotated video preview', interactive=False)
            tracks = gr.Dataframe(value=init_tracks, headers=TRACK_COLUMNS, interactive=False)
            timings = gr.Dataframe(value=init_timings, headers=['Stage', 'Seconds'], interactive=False)
        file = gr.File(value=init_file, label='Result JSON', interactive=False)
    return [answer, still, video, tracks, timings, file]


def attach(tab, status):
    choices = case_choices()
    default_case = choices[1] if len(choices) > 1 else choices[0]
    init_payload = showcase_compare_payload(default_case)
    base_init = init_payload[:6]
    imp_init = init_payload[6:12]
    summary_init = init_payload[12]
    with tab:
        with gr.Row(elem_classes=['control-panel']):
            showcase_case = gr.Dropdown(choices, value=default_case, label='Verified Before vs. After Showcase (Instant Offline Comparison)')
            path = gr.File(label='Or upload live clip/image', file_types=sorted(MEDIA_TYPES))
            prompt = gr.Dropdown(['baseline', 'p1', 'p2'], value='baseline', label='Qwen 7B prompt')
        with gr.Accordion('Vocabulary and expected result', open=False):
            custom = gr.Textbox(label='Custom vocabulary', placeholder='One species per line. Leave blank for dataset labels.', lines=3)
            full_speciesnet = gr.Checkbox(False, label=SPECIESNET_PRESET, visible=(MODEL_DIR / 'info.json').is_file(),
                                          info='Applies to SpeciesNet. Qwen keeps the dataset labels.')
            with gr.Row():
                expected_species = gr.Textbox(label='Expected species')
                expected_count = gr.Number(label='Expected count', minimum=0, precision=0)
        gr.Markdown('Qwen predicts species from full frames. The baseline count comes from MegaDetector and ByteTrack.')
        run = gr.Button('Run both pipelines live', variant='primary')
        summary = gr.HTML(summary_init)
        with gr.Row(equal_height=False, elem_classes=['workspace-grid']):
            baseline = panel('Paper baseline · Qwen 7B', base_init)
            improved = panel('Improved pipeline · A3b SpeciesNet', imp_init)

        def remember(file, request: gr.Request):
            register(request, [file] if file else [])

        showcase_case.change(
            showcase_compare_payload,
            showcase_case,
            [*baseline, *improved, summary],
            queue=False,
        )
        path.upload(remember, path, None, queue=False)
        run.click(run_compare, [path, prompt, custom, expected_species, expected_count, full_speciesnet],
                  [*baseline, *improved, summary, status], concurrency_id='local-inference', api_name='compare')
