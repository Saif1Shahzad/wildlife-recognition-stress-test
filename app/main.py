"""Launch the local Wildlife Analyzer on loopback."""
import argparse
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
from config import ROOT, settings

import gradio as gr

from app.tabs import about, analyze, batch, compare, results_explorer
from common.labels import active_vocabulary
from common.model_manager import MODELS
from improved.speciesnet_classifier import MODEL_DIR

LOG = ROOT / 'logs' / 'app.log'


def preload(load_qwen, progress=gr.Progress()):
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
        raise gr.Error('A model could not load. Check the local model cache and Details.') from None


def details():
    if not LOG.is_file():
        return 'The local log is empty.'
    with LOG.open('rb') as handle:
        handle.seek(max(0, LOG.stat().st_size - 10000))
        return handle.read().decode(errors='replace')


def build_app():
    with gr.Blocks(analytics_enabled=False, title='Wildlife Analyzer', delete_cache=(60, 3600)) as demo:
        gr.HTML('''<header class="wild-header"><div><p>CAMERA TRAP LAB</p><h1>Wildlife Analyzer</h1>
        <span>Identify and count animals in your own footage.</span></div><div class="local-tag">Local inference</div></header>''')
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
    theme = gr.themes.Base(primary_hue=gr.themes.colors.emerald, neutral_hue=gr.themes.colors.slate,
                           font=['system-ui', 'sans-serif'], font_mono=['monospace'])
    page.launch(server_name='127.0.0.1', server_port=args.port, share=False, show_error=False,
                max_file_size='512mb', run_history=False, enable_monitoring=False, footer_links=[],
                theme=theme, css_paths=[ROOT / 'app' / 'style.css'],
                allowed_paths=[str(session.SESSIONS)],
                blocked_paths=[str(ROOT / 'models_cache'), str(ROOT / '.git')])


if __name__ == '__main__':
    main()
