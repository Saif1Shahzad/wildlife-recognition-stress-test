"""Explain the supported workflows and their measured limitations."""
import gradio as gr

from config import DOCS, RESULTS, ROOT, read_json


def attach(tab):
    with tab:
        gr.Markdown('### How the two pipelines work')
        gr.HTML('<div class="process"><div>Sample frames</div><div>MegaDetector</div><div>ByteTrack</div>'
                '<div>Classify crops</div><div>Species and count</div></div>')
        report = RESULTS / 'speciesnet_qwen_test.json'
        facts = ''
        if report.is_file():
            groups = [(name, row['accuracy']) for name, row in read_json(report).items()
                      if name not in {'overall', 'empty'} and row['accuracy'] is not None]
            if groups:
                best, top = max(groups, key=lambda entry: entry[1])
                worst, bottom = min(groups, key=lambda entry: entry[1])
                facts = (f'In the saved SpeciesNet evaluation, the highest category accuracy was '
                         f'**{best.replace("_", " ")} ({top:.1%})** and the lowest was '
                         f'**{worst.replace("_", " ")} ({bottom:.1%})**.\n\n')
        gr.Markdown(f'''### Limitations

{facts}SpeciesNet v4.0.3a uses its fixed taxonomy. Custom vocabulary uses BioCLIP. Qwen2.5-VL 7B runs in MLX for the baseline and optional fallback.

- Closed-vocabulary models can mislabel species outside the active list. Review low scores and uncertain results.
- Counts can be wrong under occlusion or in crowded herds. A single image uses visible detections.
- Infrared obscures color. Small animals and aerial views remain challenging.
- Confidence scores are relative model scores. The person warning depends on detections in sampled frames.
- Annotated previews play the screened sample frames. They condense the original timeline.
''')
        card = DOCS / 'dataset_card.md'
        if card.is_file():
            with gr.Accordion('Dataset', open=False):
                gr.Markdown(card.read_text())
        credits = ROOT / 'THIRD_PARTY.md'
        if credits.is_file():
            with gr.Accordion('Credits and licenses', open=False):
                gr.Markdown(credits.read_text())
