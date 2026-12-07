"""Analyze uploads using the same inference entry point as the CLI."""
import logging
from pathlib import Path

import gradio as gr

from app.rendering import media_files, result_download, track_table, verdict
from app.session import register, workspace
from app.showcase import case_choices, showcase_analyze_payload
from common.inference import analyze
from common.labels import SPECIESNET_PRESET, WILDLIFE_PRESET, active_vocabulary
from common.model_manager import MODELS
from common.video_io import MEDIA_TYPES, VIDEO_TYPES
from config import settings
from improved.infer import Options
from improved.speciesnet_classifier import MODEL_DIR

TRACK_COLUMNS = ['Track', 'Species', 'Score', 'Top candidates', 'Frames', 'Source']


def run_analysis(files, preset, custom, classifier, cascade, sahi, ir, fallback, merge, empty_cutoff,
                 unknown_cutoff, crop_count, expected_species, expected_count, request: gr.Request,
                 progress=gr.Progress(), allow_person_preview=False):
    if not files:
        raise gr.Error('Upload a video or image first.')
    try:
        vocab = active_vocabulary(preset, custom)
        if vocab.native_speciesnet:
            classifier = 'speciesnet'
        elif preset == 'Custom':
            classifier = 'bioclip'
        options = Options.from_config(settings(), classifier=classifier, cascade=cascade, sahi=sahi,
                                      enhance_ir=ir, vlm_fallback=fallback, merge_tracks=merge,
                                      empty_threshold=empty_cutoff, unknown_threshold=unknown_cutoff,
                                      crop_count=int(crop_count))
        folder = workspace(request, files)
        records = []
        presentation = None
        for index, item in enumerate(files):
            def report(value, message):
                progress(0.96 * (index + value) / len(files), desc=message)

            result, scan, crops = analyze(item, vocab, options=options,
                                          progress=report)[0]
            records.append(result.to_json())
            if presentation is None:
                presentation = result, scan, crops
        result, scan, crops = presentation
        progress(0.98, desc='Preparing the annotated preview')
        still, video, media_download = media_files(result, scan, folder, files[0],
                                                   allow_person_preview=allow_person_preview)
        if result.flags['person_detected'] and not allow_person_preview and Path(files[0]).suffix.lower() in VIDEO_TYPES:
            result.warnings.append('To play this video locally, enable “Show preview if a person is detected” and analyze again.')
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
    presets = [WILDLIFE_PRESET, 'Dataset species', 'Custom'] if speciesnet_ready else ['Dataset species', 'Custom']
    native_count = 0
    if speciesnet_ready:
        try:
            native_count = len(active_vocabulary(SPECIESNET_PRESET).labels)
        except ValueError:
            logging.warning('Full SpeciesNet vocabulary is unavailable. Check the cached classifier labels.')
        else:
            presets.insert(0, SPECIESNET_PRESET)
    initial_vocab = (f'{native_count:,} native SpeciesNet classes' if native_count else
                     f'{len(active_vocabulary(presets[0]).labels)} active labels')
    choices = case_choices()
    with tab:
        with gr.Row(elem_classes=['workspace-grid']):
            with gr.Column(scale=4, min_width=320, elem_classes=['control-panel']):
                files = gr.File(label='Video or images', file_count='multiple', file_types=sorted(MEDIA_TYPES))
                with gr.Row():
                    classifier = gr.Dropdown(classifiers, value=classifiers[0], label='Classifier',
                                             interactive=presets[0] != SPECIESNET_PRESET)
                    preset = gr.Dropdown(presets, value=presets[0], label='Vocabulary')
                custom = gr.Textbox(label='Species list', lines=4, placeholder='Common name | scientific name', visible=False)
                vocab_size = gr.Markdown(initial_vocab)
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
                allow_person_preview = gr.Checkbox(False, label='Show preview if a person is detected')
                run = gr.Button('Analyze media', variant='primary')
                with gr.Accordion('Try a recorded example', open=False):
                    sample_case = gr.Dropdown(choices, value=None, label='Choose an example')
            with gr.Column(scale=7, min_width=340):
                verdict_view = gr.HTML()
                video = gr.Video(label='Annotated video preview', interactive=False,
                                 height=340, elem_id='analyze-video-preview')
                gr.Markdown('Live uploads play at the source speed, with boxes and labels near detections. '
                            'For images, see **Annotated frame** below.')
                with gr.Tabs():
                    with gr.Tab('Annotated frame'):
                        still = gr.Image(label='Scanned frame', interactive=False, height=340)
                    with gr.Tab('Classification crops'):
                        crops = gr.Gallery(label='Sharpest crops', columns=3, height=340)
                with gr.Row():
                    json_file = gr.File(label='Result JSON', interactive=False)
                    annotated = gr.File(label='Download annotated media', interactive=False)
        with gr.Accordion('Tracks and timings', open=True):
            tracks = gr.Dataframe(headers=TRACK_COLUMNS, interactive=False)
            timings = gr.Dataframe(headers=['Stage', 'Seconds'], interactive=False)

        def remember(paths, request: gr.Request):
            register(request, paths)

        def vocab_info(mode, text):
            try:
                count = len(active_vocabulary(mode, text).labels)
                if mode == SPECIESNET_PRESET:
                    return f'{count:,} native SpeciesNet classes'
                return f'{count} active labels.' + (' Custom labels use BioCLIP.' if mode == 'Custom' else '')
            except ValueError:
                return 'Enter one species per line.'

        def select_classifier(mode, current):
            if mode == SPECIESNET_PRESET:
                return gr.update(value='speciesnet', interactive=False)
            if mode == 'Custom':
                return gr.update(value='bioclip', interactive=False)
            return gr.update(value=current, interactive=True)

        sample_case.change(
            showcase_analyze_payload,
            sample_case,
            [verdict_view, still, video, tracks, timings, crops, json_file, annotated],
            queue=False,
        )
        files.upload(remember, files, None, queue=False)
        preset.change(lambda mode: gr.update(visible=mode == 'Custom'), preset, custom, queue=False)
        preset.change(select_classifier, [preset, classifier], classifier, queue=False)
        preset.change(vocab_info, [preset, custom], vocab_size, queue=False)
        custom.change(vocab_info, [preset, custom], vocab_size, queue=False)
        reset.click(lambda: (defaults.empty_threshold, defaults.unknown_threshold, defaults.crop_count),
                    outputs=[empty_cutoff, unknown_cutoff, crop_count], queue=False)
        run.click(run_analysis, [files, preset, custom, classifier, cascade, sahi, ir, fallback, merge,
                                  empty_cutoff, unknown_cutoff, crop_count, expected_species, expected_count,
                                  allow_person_preview],
                  [verdict_view, still, video, tracks, timings, crops, json_file, annotated, status],
                  concurrency_id='local-inference', api_name='analyze')
