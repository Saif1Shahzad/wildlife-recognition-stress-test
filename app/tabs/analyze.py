"""Analyze uploads using the same inference entry point as the CLI."""
import logging

import gradio as gr

from app.rendering import media_files, result_download, track_table, verdict
from app.session import register, workspace
from app.showcase import case_choices, showcase_analyze_payload
from common.inference import analyze
from common.labels import active_vocabulary
from common.model_manager import MODELS
from common.video_io import MEDIA_TYPES
from config import settings
from improved.infer import Options
from improved.speciesnet_classifier import MODEL_DIR

TRACK_COLUMNS = ['Track', 'Species', 'Score', 'Top candidates', 'Frames', 'Source']


def run_analysis(files, preset, custom, classifier, cascade, sahi, ir, fallback, merge, empty_cutoff,
                 unknown_cutoff, crop_count, expected_species, expected_count, request: gr.Request,
                 progress=gr.Progress()):
    if not files:
        raise gr.Error('Upload a video or image first.')
    try:
        vocab = active_vocabulary(preset, custom)
        classifier = 'bioclip' if preset == 'Custom' else classifier
        options = Options.from_config(settings(), classifier=classifier, cascade=cascade, sahi=sahi,
                                      enhance_ir=ir, vlm_fallback=fallback, merge_tracks=merge,
                                      empty_threshold=empty_cutoff, unknown_threshold=unknown_cutoff,
                                      crop_count=int(crop_count))
        folder = workspace(request, files)
        records = []
        presentation = None
        for index, item in enumerate(files):
            result, scan, crops = analyze(item, vocab, options=options,
                                           progress=lambda value, message: progress((index + value) / len(files), desc=message))[0]
            records.append(result.to_json())
            if presentation is None:
                presentation = result, scan, crops
        result, scan, crops = presentation
        still, video, media_download = media_files(result, scan, folder)
        if len(records) > 1:
            from config import write_json

            download = folder / 'results.json'
            write_json(download, records)
            result.warnings.append(f'Showing the first of {len(records)} files. JSON includes all analyzed files.')
        else:
            download = result_download(result, folder)
        timing = [[step.replace('_', ' ').title(), round(value, 3)] for step, value in result.timings.items()]
        return (verdict(result, expected_species, expected_count), still, video, track_table(result),
                timing, crops, str(download), media_download, MODELS.status())
    except ValueError as error:
        logging.exception('Analyze rejected input')
        raise gr.Error(str(error)) from None
    except Exception:
        logging.exception('Analyze failed')
        raise gr.Error('Analysis failed. See Details for the local diagnostic log.') from None


def attach(tab, status):
    config = settings()
    defaults = Options.from_config(config)
    speciesnet_ready = (MODEL_DIR / 'info.json').is_file()
    classifiers = ['speciesnet', 'bioclip'] if speciesnet_ready else ['bioclip']
    choices = case_choices()
    init_verdict, init_still, init_video, init_tracks, init_timings, init_crops, init_json, init_annotated = showcase_analyze_payload(choices[0])
    with tab:
        with gr.Row(elem_classes=['workspace-grid']):
            with gr.Column(scale=4, min_width=320, elem_classes=['control-panel']):
                gr.HTML(
                    '<div class="showcase-card"><strong>Instant Verified Case Inspector</strong>'
                    '<p>Browse Study 2 RTX PRO 6000 benchmark outputs offline, or upload your own clip below for live inference.</p></div>'
                )
                sample_case = gr.Dropdown(choices, value=choices[0], label='Quick-inspect verified clip')
                gr.Markdown('### Live Upload')
                files = gr.File(label='Video or images', file_count='multiple', file_types=sorted(MEDIA_TYPES))
                with gr.Row():
                    classifier = gr.Dropdown(classifiers, value=classifiers[0], label='Classifier')
                    preset = gr.Dropdown(['Dataset species', 'Custom'], value='Dataset species', label='Vocabulary')
                custom = gr.Textbox(label='Species list', lines=4, placeholder='Common name | scientific name', visible=False)
                vocab_size = gr.Markdown(f'{len(active_vocabulary().labels)} active labels')
                with gr.Accordion('Pipeline options', open=False):
                    cascade = gr.Checkbox(True, label='Empty gate')
                    sahi = gr.Checkbox(False, label='Adaptive SAHI')
                    ir = gr.Checkbox(False, label='IR contrast enhancement')
                    fallback = gr.Checkbox(False, label='Qwen fallback for uncertain tracks')
                    merge = gr.Checkbox(False, label='Merge nearby tracklets')
                    empty_cutoff = gr.Slider(.10, .95, value=defaults.empty_threshold, step=.01, label='Empty-gate threshold')
                    unknown_cutoff = gr.Slider(0, 1, value=defaults.unknown_threshold, step=.01, label='Uncertainty threshold')
                    crop_count = gr.Slider(1, 8, value=defaults.crop_count, step=1, label='Crops per track')
                    reset = gr.Button('Reset thresholds', size='sm')
                with gr.Accordion('Expected result', open=False):
                    expected_species = gr.Textbox(label='Expected species')
                    expected_count = gr.Number(label='Expected count', minimum=0, precision=0)
                run = gr.Button('Analyze media', variant='primary')
            with gr.Column(scale=7, min_width=340):
                verdict_view = gr.HTML(init_verdict)
                with gr.Tabs():
                    with gr.Tab('Annotated frame'):
                        still = gr.Image(value=init_still, label='Scanned frame', interactive=False, height=340)
                    with gr.Tab('Sampled video'):
                        video = gr.Video(value=init_video, label='Annotated sampled frames', interactive=False, height=340)
                    with gr.Tab('Classification crops'):
                        crops = gr.Gallery(value=init_crops, label='Sharpest crops', columns=3, height=340)
                with gr.Row():
                    json_file = gr.File(value=init_json, label='Result JSON', interactive=False)
                    annotated = gr.File(value=init_annotated, label='Download annotated media', interactive=False)
        with gr.Accordion('Tracks and timings', open=True):
            tracks = gr.Dataframe(value=init_tracks, headers=TRACK_COLUMNS, interactive=False)
            timings = gr.Dataframe(value=init_timings, headers=['Stage', 'Seconds'], interactive=False)

        def remember(paths, request: gr.Request):
            register(request, paths)

        def vocab_info(mode, text):
            try:
                count = len(active_vocabulary(mode, text).labels)
                more = ' Large vocabularies can increase confusion.' if count > 80 else ''
                return f'{count} active labels.' + (' Custom labels use BioCLIP.' if mode == 'Custom' else '') + more
            except ValueError:
                return 'Enter one species per line.'

        sample_case.change(
            showcase_analyze_payload,
            sample_case,
            [verdict_view, still, video, tracks, timings, crops, json_file, annotated],
            queue=False,
        )
        files.upload(remember, files, None, queue=False)
        preset.change(lambda mode: gr.update(visible=mode == 'Custom'), preset, custom, queue=False)
        preset.change(vocab_info, [preset, custom], vocab_size, queue=False)
        custom.change(vocab_info, [preset, custom], vocab_size, queue=False)
        reset.click(lambda: (defaults.empty_threshold, defaults.unknown_threshold, defaults.crop_count),
                    outputs=[empty_cutoff, unknown_cutoff, crop_count], queue=False)
        run.click(run_analysis, [files, preset, custom, classifier, cascade, sahi, ir, fallback, merge,
                                  empty_cutoff, unknown_cutoff, crop_count, expected_species, expected_count],
                  [verdict_view, still, video, tracks, timings, crops, json_file, annotated, status],
                  concurrency_id='local-inference', api_name='analyze')
