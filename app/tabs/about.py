"""Explain the supported workflows and their measured limitations."""
import gradio as gr

from config import DOCS, RESULTS, ROOT, read_json


def attach(tab):
    with tab:
        gr.Markdown('### Detector-First Pipeline Architecture (`A3b_speciesnet_temporal`)')
        gr.HTML(
            '<div class="process">'
            '<div class="process-step"><small>01</small><strong>Sample Frames</strong><span>Deterministic segment-center N-frame extraction</span></div>'
            '<div class="process-step"><small>02</small><strong>MegaDetectorV6</strong><span>Animal localization + ByteTrack tracklets</span></div>'
            '<div class="process-step"><small>03</small><strong>Temporal Empty Gate</strong><span>Multi-frame &amp; static-box artifact rejection</span></div>'
            '<div class="process-step"><small>04</small><strong>Sharp Crops</strong><span>Laplacian variance crop selection per track</span></div>'
            '<div class="process-step"><small>05</small><strong>SpeciesNet / BioCLIP</strong><span>Taxonomy classification (or custom open-vocab)</span></div>'
            '<div class="process-step"><small>06</small><strong>Species &amp; Count</strong><span>Calibrated track aggregation &amp; verdict</span></div>'
            '</div>'
        )
        report = RESULTS / 'speciesnet_qwen_test.json'
        facts = ''
        if report.is_file():
            groups = [(name, row['accuracy']) for name, row in read_json(report).items()
                      if name not in {'overall', 'empty'} and row['accuracy'] is not None]
            if groups:
                best, top = max(groups, key=lambda entry: entry[1])
                worst, bottom = min(groups, key=lambda entry: entry[1])
                facts = (f'In the saved Study 1 SpeciesNet evaluation (`n=218`), the highest category accuracy was '
                         f'**{best.replace("_", " ")} ({top:.1%})** and the lowest was '
                         f'**{worst.replace("_", " ")} ({bottom:.1%})**. '
                         'In the 130-clip Study 2 confirmatory ablation (`A3b_speciesnet_temporal`), clean camera-trap '
                         'accuracy reached **71.8%** vs. **53.8%** for Qwen 7B (`52.0%` overall, `43.1%` empty F1, '
                         '`0.59` count MAE at `0.28 s/clip`).\n\n')
        gr.Markdown(f'''### Runtime & Known Limitations

{facts}SpeciesNet v4.0.3a uses its fixed taxonomy. Custom vocabulary uses BioCLIP. Qwen2.5-VL-7B supports Apple Silicon MLX (4-bit) as well as CUDA/CPU Hugging Face `transformers` (`bfloat16`).

- Closed-vocabulary models can mislabel species outside the active list. Review low scores and uncertain results.
- Counts can be wrong under occlusion or in crowded herds. A single image uses visible detections.
- Monochrome infrared obscures color. Small camouflaged animals and overhead aerial drone views remain challenging.
- Confidence scores are relative model scores. The person warning depends on detections in sampled frames.
- Annotated previews play the screened sample frames and condense the original timeline.
''')
        card = DOCS / 'dataset_card.md'
        if card.is_file():
            with gr.Accordion('Dataset', open=False):
                gr.Markdown(card.read_text(encoding='utf-8'))
        credits = ROOT / 'THIRD_PARTY.md'
        if credits.is_file():
            with gr.Accordion('Credits and licenses', open=False):
                gr.Markdown(credits.read_text(encoding='utf-8'))
