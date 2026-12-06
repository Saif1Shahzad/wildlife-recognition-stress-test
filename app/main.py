"""Launch the local Wildlife Analyzer on loopback."""
import argparse
import inspect
import logging
import os
from pathlib import Path
import sys
from time import perf_counter

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'

from app import session
from app.showcase import kpi_banner_html
from config import DETECTOR_PATH, DOCS, QWEN_LOCAL, ROOT, settings

import gradio as gr

from app.tabs import about, analyze, batch, compare, results_explorer
from common.labels import active_vocabulary
from common.model_manager import MODELS
from improved.speciesnet_classifier import MODEL_DIR

LOG = ROOT / 'logs' / 'app.log'
CSS_PATH = ROOT / 'app' / 'style.css'


def _theme():
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.emerald,
        neutral_hue=gr.themes.colors.slate,
        font=['system-ui', 'sans-serif'],
        font_mono=['monospace'],
    )
    try:
        return theme.set(
            body_background_fill='#07110e',
            body_background_fill_dark='#07110e',
            block_background_fill='#0b1914',
            block_background_fill_dark='#0b1914',
            block_border_color='#1a382c',
            block_border_color_dark='#1a382c',
            body_text_color='#ecfdf5',
            body_text_color_dark='#ecfdf5',
            block_label_text_color='#98b9aa',
            block_label_text_color_dark='#98b9aa',
            input_background_fill='#10241d',
            input_background_fill_dark='#10241d',
        )
    except Exception:
        return theme


def _app_css():
    return CSS_PATH.read_text(encoding='utf-8') if CSS_PATH.is_file() else ''


def preload(load_qwen, progress=gr.Progress()):
    detector_ready = DETECTOR_PATH.is_file()
    qwen_ready = (not load_qwen) or (QWEN_LOCAL / 'config.json').is_file()
    if not (detector_ready and qwen_ready):
        gr.Info('Local model weights are not cached on this machine yet. Showing cache status and offline-ready mode.')
        return MODELS.cache_report()
    try:
        with MODELS.lock:
            progress(0.15, desc='Loading MegaDetector')
            MODELS.get_detector()
            progress(0.4, desc='Loading species classifier')
            name = 'speciesnet' if (MODEL_DIR / 'info.json').exists() else 'bioclip'
            MODELS.get_classifier(name, active_vocabulary(), settings()['tuned']['template'])
            if load_qwen:
                progress(0.72, desc='Loading Qwen 7B')
                MODELS.get_vlm()
        return MODELS.status()
    except Exception:
        logging.exception('Preload failed')
        gr.Warning('Could not initialize local models in memory. Check Details for diagnostics.')
        return MODELS.cache_report()


def details():
    if not LOG.is_file():
        return 'The local log is empty.'
    with LOG.open('rb') as handle:
        handle.seek(max(0, LOG.stat().st_size - 10000))
        return handle.read().decode(errors='replace')


def build_app():
    session.SESSIONS.mkdir(parents=True, exist_ok=True)
    launch_params = inspect.signature(gr.Blocks.launch).parameters
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs = {'analytics_enabled': False, 'title': 'Wildlife Analyzer', 'delete_cache': (60, 3600)}
    if 'theme' not in launch_params and 'theme' in blocks_params:
        blocks_kwargs['theme'] = _theme()
    if 'css' not in launch_params and 'css' in blocks_params:
        blocks_kwargs['css'] = _app_css()
    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            '''<header class="wild-header"><div><p>CONSERVATION VISION LAB · STRESS-TEST BENCHMARK</p>
            <h1>Wildlife Analyzer</h1>
            <span>Detector-first species recognition, temporal empty-burst gating, and side-by-side Qwen2.5-VL stress evaluation across camera-trap, infrared, and drone footage.</span></div>
            <div class="local-tag"><span class="status-dot" aria-hidden="true"></span>Verified Telemetry &amp; Local Engine</div></header>'''
        )
        gr.HTML(kpi_banner_html())
        with gr.Tabs():
            analyze_tab = gr.Tab('Analyze')
            compare_tab = gr.Tab('Compare')
            batch_tab = gr.Tab('Batch')
            results_tab = gr.Tab('Results explorer')
            about_tab = gr.Tab('About')
        with gr.Accordion('Model status', open=False):
            status = gr.Markdown(MODELS.status())
            with gr.Row():
                load_qwen = gr.Checkbox(False, label='Include Qwen 7B')
                warm = gr.Button('Preload models', size='sm')
            gr.Markdown('The first run includes model loading. Inference jobs share one GPU queue.')
        with gr.Accordion('Details', open=False):
            refresh = gr.Button('Read local log', size='sm')
            text = gr.Textbox(label='Diagnostic log', interactive=False, lines=8)
        analyze.attach(analyze_tab, status)
        compare.attach(compare_tab, status)
        batch.attach(batch_tab, status)
        results_explorer.attach(results_tab)
        about.attach(about_tab)
        warm.click(preload, load_qwen, status, concurrency_id='local-inference')
        refresh.click(details, outputs=text, queue=False)

        def unload(request: gr.Request):
            session.clear(request)

        demo.unload(unload)
    return demo.queue(max_size=8, default_concurrency_limit=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()
    LOG.parent.mkdir(exist_ok=True)
    logging.basicConfig(filename=LOG, level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    session.initialize()
    started = perf_counter()
    page = build_app()
    print(f'Wildlife Analyzer built in {perf_counter() - started:.2f}s. Starting localhost.', flush=True)
    launch_params = inspect.signature(gr.Blocks.launch).parameters
    launch_kwargs = {
        'server_name': '127.0.0.1',
        'server_port': args.port,
        'share': False,
        'show_error': False,
        'max_file_size': '512mb',
        'enable_monitoring': False,
        'allowed_paths': [
            str(session.SESSIONS),
            str(DOCS / 'report_assets'),
            str(ROOT / 'presentation' / 'assets'),
        ],
        'blocked_paths': [str(ROOT / 'models_cache'), str(ROOT / '.git')],
    }
    optional_launch = {
        'run_history': False,
        'footer_links': [],
        'theme': _theme(),
        'css': _app_css(),
    }
    for key, value in optional_launch.items():
        if key in launch_params:
            launch_kwargs[key] = value
    page.launch(**launch_kwargs)


if __name__ == '__main__':
    main()
