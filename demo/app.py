"""Local Gradio demonstration app for offline failure replay and live video inference."""
import importlib.util
from pathlib import Path
from time import perf_counter

from config import DATA, DOCS, RESULTS, read_json, settings
from dataset import CLIPS, vocabulary


FAILURE_ASSETS_DIR = DOCS / 'report_assets' / 'failure_analysis'
FIGURES_DIR = DOCS / 'report_assets' / 'figures'

VERIFIED_COMPARISON_MD = """
### Recorded Test-Split Comparison (218 Clips: 183 Non-Empty, 35 Empty)
| System | Exact Label Acc (183) | Strict Species Acc (134) | Empty F1 (35) | Count MAE | Mean Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Qwen 7B plain (baseline)** | 18.6% | 19.4% | 0.0% | 1.22 | 24.74 s/clip |
| **Detector + Context Qwen** | 14.2% | — | 36.4% | 0.99 | 5.06 s/clip |
| **Detector + BioCLIP** | 17.5% | 22.4% | 36.4% | 0.99 | 1.84 s/clip |
| **Detector + SpeciesNet** | **37.2%** | **43.3%** | 36.4% | **0.99** | 2.32 s/clip |

*Source: `docs/submission_audit.md`. SpeciesNet gain on strict species (+23.9 pp, 95% paired CI +9.7 to +38.2 pp) is exploratory on the reused test split.*
"""


def _available_runtime():
    required = ('PytorchWildlife', 'supervision', 'ultralytics', 'open_clip')
    missing = [pkg for pkg in required if importlib.util.find_spec(pkg) is None]
    return len(missing) == 0, missing


def _load_manifest_by_category(category):
    rows = read_json(DATA / 'ground_truth.json')
    if category == 'all':
        return rows
    return [r for r in rows if r['category'] == category]


def _lookup_saved_prediction(path, clip_id):
    if not path.is_file():
        return None
    preds = read_json(path).get('predictions', {})
    return preds.get(clip_id)


def inspect_curated_clip(category, clip_choice):
    rows = {r['clip_id']: r for r in read_json(DATA / 'ground_truth.json')}
    row = rows.get(clip_choice)
    if row is None:
        return 'Select a clip from the manifest.', None, None

    gt_species = 'EMPTY' if row['is_empty'] else row['species']
    base_pred = _lookup_saved_prediction(RESULTS / 'baseline_qwen_baseline.json', clip_choice)
    imp_pred = (
        _lookup_saved_prediction(RESULTS / 'improved_speciesnet.json', clip_choice)
        or _lookup_saved_prediction(RESULTS / 'improved.json', clip_choice)
    )

    lines = [
        f"### Clip: `{clip_choice}`",
        f"- **Source / Category:** `{row['source']}` / `{row['category']}`"
        + (f" (`{row['stress_type']}`)" if 'stress_type' in row else ''),
        f"- **Ground Truth:** `{gt_species}` | **Count:** `{row['animal_count']}`",
    ]
    if base_pred:
        lines.append(
            f"- **Baseline (Qwen 7B + ByteTrack):** `{base_pred.get('species')}` "
            f"(count={base_pred.get('animal_count')}, latency={base_pred.get('latency_seconds', 0):.2f}s)"
        )
    else:
        lines.append("- **Baseline (Qwen 7B + ByteTrack):** *Raw `results/baseline_qwen_baseline.json` not cached locally.*")

    if imp_pred:
        lines.append(
            f"- **Improved Pipeline:** `{imp_pred.get('species')}` "
            f"(count={imp_pred.get('animal_count')}, latency={imp_pred.get('latency_seconds', 0):.2f}s)"
        )
    else:
        lines.append("- **Improved Pipeline:** *Raw `results/improved*.json` not cached locally.*")

    video_path = CLIPS / clip_choice
    video_out = str(video_path) if video_path.is_file() else None
    pngs = sorted(FAILURE_ASSETS_DIR.glob('*.png'))
    contact_sheet = str(pngs[0]) if pngs else None
    if category == 'stress' and len(pngs) >= 15:
        contact_sheet = str(pngs[14])  # 015.png shows sa_fari_000542_low_light & blur
    elif category == 'empty' and len(pngs) >= 65:
        contact_sheet = str(pngs[15])
    return '\n'.join(lines), video_out, contact_sheet


def run_live_inference(video_file, classifier_choice, use_temporal_gate, use_sahi, use_ir_enhance, use_track_merge):
    if video_file is None:
        return None, 'Upload an `.mp4` clip first.', ''
    ready, missing = _available_runtime()
    if not ready:
        msg = (
            '### Live Inference Requires Local Detector & Classifier Weights\n'
            f'Missing Python packages in current environment: `{", ".join(missing)}`.\n\n'
            'To run live inference:\n'
            '1. Install dependencies (`pip install -r requirements-cuda.txt` or `requirements.txt`, plus '
            '`pip install --no-deps PytorchWildlife==1.3.1`).\n'
            '2. Cache weights with `python -m scripts.download_models`.\n'
            '3. Re-launch `python -m demo.app`.'
        )
        return None, msg, ''

    import cv2
    from baseline.detector_tracker import track_frames
    from baseline.frame_sampling import sample_frames
    from improved.adaptive_sahi import detect_with_sahi
    from improved.bioclip_classifier import Classifier
    from improved.detector_stage import candidate_tracks
    from improved.temporal_gate import has_temporal_support
    from improved.track_aggregation import classify_tracks, ranked_crops
    from improved.track_merger import merge_tracks
    from improved.viewpoint_router import ViewpointRouter
    from models import Detector
    from PIL import Image

    cfg = settings()
    params = cfg['tuned']
    labels = vocabulary()
    t0 = perf_counter()
    detector = Detector()
    sampled = dict(sample_frames(Path(video_file), cfg['detector_frames']))
    det_frames = []
    for idx, frame in sampled.items():
        if use_sahi:
            boxes = detect_with_sahi(frame, detector, params['empty_threshold'])
        else:
            det = detector.detect(frame, params['empty_threshold'])
            boxes = [[*map(float, box), float(conf)] for box, conf in zip(det.xyxy, det.confidence)]
        det_frames.append([idx, boxes])
    det_time = perf_counter() - t0

    if use_temporal_gate:
        supported, det_frames, _ = has_temporal_support(det_frames, gate_conf=params['empty_threshold'])
        tracks, maximum = candidate_tracks(det_frames, params['empty_threshold']) if supported else ({}, 0)
    else:
        tracks, maximum = candidate_tracks(det_frames, params['empty_threshold'])

    t1 = perf_counter()
    first = next(iter(sampled.values()))
    h, w = first.shape[:2]
    if use_track_merge and tracks:
        tracks = merge_tracks(tracks, (w, h))
        _, maximum = track_frames(det_frames, params['empty_threshold'])

    if maximum == 0:
        species, prob = 'none (EMPTY)', 1.0
    else:
        padding = 0.0 if classifier_choice == 'speciesnet' else params['padding']
        if classifier_choice == 'speciesnet':
            from improved.speciesnet_classifier import SpeciesNet
            clf = SpeciesNet(labels)
        elif classifier_choice == 'hybrid':
            from improved.speciesnet_classifier import SpeciesNet
            bioclip = Classifier(labels, [params['template']])
            router = ViewpointRouter(bioclip.model)
            mid = sampled[sorted(sampled)[len(sampled) // 2]]
            is_air = router.is_aerial([Image.fromarray(cv2.cvtColor(mid, cv2.COLOR_BGR2RGB))])
            clf = bioclip if is_air else SpeciesNet(labels)
            padding = 0.4 if is_air else 0.0
        else:
            clf = Classifier(labels, [params['template']])
        crops = ranked_crops(tracks, sampled, padding, params['crops_per_track'], enhance_ir=use_ir_enhance)
        species, prob = classify_tracks(clf, crops, params['template'], params['crops_per_track'])
    cls_time = perf_counter() - t1

    out_path = Path(video_file).with_name('annotated_preview.mp4')
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*'mp4v'), 4, (w, h))
    box_map = {idx: boxes for idx, boxes in det_frames}
    for idx in sorted(sampled):
        canvas = sampled[idx].copy()
        for x1, y1, x2, y2, conf in box_map.get(idx, []):
            cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (52, 211, 153), 2)
            cv2.putText(canvas, f'{species} {conf:.2f}', (int(x1), max(20, int(y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (52, 211, 153), 2)
        writer.write(canvas)
    writer.release()

    summary = (
        f"### Prediction: `{species}`\n"
        f"- **Empty Flag:** `{maximum == 0}` | **Animal Count:** `{maximum}` | **Confidence:** `{(prob or 0):.2%}`\n"
        f"- **Stage Latency:** Detection `{det_time:.2f}s` + Tracking/Classification `{cls_time:.2f}s`"
    )
    return str(out_path), summary, f'{det_time + cls_time:.2f}s total'


def build_demo():
    import gradio as gr

    rows = read_json(DATA / 'ground_truth.json')
    categories = ['all', 'night', 'small_camouflaged', 'occlusion_multi', 'aerial', 'empty', 'stress', 'standard_day']
    clip_ids = [r['clip_id'] for r in rows]
    png_sheets = [str(p) for p in sorted(FAILURE_ASSETS_DIR.glob('*.png'))[:12]]
    fig_paths = [str(p) for p in sorted(FIGURES_DIR.glob('*.png'))]

    with gr.Blocks(title='Wildlife Recognition Stress Test Demo') as app:
        gr.Markdown(
            '# Wildlife Recognition Stress Test — Interactive Demo\n'
            'Compare the Real-Wild-VLM Qwen2.5-VL-7B baseline against detector-first specialist pipelines '
            'across camera-trap, IR night, occlusion, aerial, empty, and synthetic stress clips.'
        )
        with gr.Tab('1. Curated Failure & Manifest Explorer (Offline)'):
            with gr.Row():
                cat_dd = gr.Dropdown(choices=categories, value='stress', label='Filter Category')
                clip_dd = gr.Dropdown(choices=clip_ids, value=clip_ids[0], label='Clip ID')
            info_md = gr.Markdown()
            with gr.Row():
                clip_video = gr.Video(label='Source Clip (when data/clips/ is mounted)')
                sheet_img = gr.Image(label='Failure Analysis Contact Sheet (docs/report_assets/failure_analysis/)')

            def _filter_clips(cat):
                filtered = [r['clip_id'] for r in _load_manifest_by_category(cat)]
                return gr.Dropdown(choices=filtered, value=filtered[0] if filtered else None)

            cat_dd.change(_filter_clips, inputs=[cat_dd], outputs=[clip_dd])
            clip_dd.change(inspect_curated_clip, inputs=[cat_dd, clip_dd], outputs=[info_md, clip_video, sheet_img])
            if png_sheets:
                gr.Gallery(value=png_sheets, label='Sampled Dev Baseline Failure Sheets', columns=3, height='auto')

        with gr.Tab('2. Live Video Inference'):
            with gr.Row():
                vid_in = gr.Video(label='Upload Wildlife Clip (.mp4)')
                with gr.Column():
                    clf_radio = gr.Radio(['hybrid', 'speciesnet', 'bioclip'], value='hybrid', label='Classifier Mode')
                    tgate_chk = gr.Checkbox(value=True, label='Temporal + Static-Box Empty Gate')
                    sahi_chk = gr.Checkbox(value=True, label='Adaptive SAHI Tiling')
                    ir_chk = gr.Checkbox(value=True, label='IR/Low-Light CLAHE Enhancement')
                    merge_chk = gr.Checkbox(value=True, label='Track Pruning & Merging')
                    run_btn = gr.Button('Run Improved Pipeline', variant='primary')
            out_vid = gr.Video(label='Annotated Track Output')
            out_md = gr.Markdown()
            out_lat = gr.Textbox(label='Measured End-to-End Runtime')
            run_btn.click(
                run_live_inference,
                inputs=[vid_in, clf_radio, tgate_chk, sahi_chk, ir_chk, merge_chk],
                outputs=[out_vid, out_md, out_lat],
            )

        with gr.Tab('3. Benchmark Results & Figures'):
            gr.Markdown(VERIFIED_COMPARISON_MD)
            if fig_paths:
                gr.Gallery(value=fig_paths, label='Experimental & Dataset Figures', columns=2, height='auto')

    return app


def main():
    import argparse

import utils.transport
import utils.session
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--share', action='store_true')
    args = parser.parse_args()
    app = build_demo()
    app.launch(server_port=args.port, share=args.share)


if __name__ == '__main__':
    main()
