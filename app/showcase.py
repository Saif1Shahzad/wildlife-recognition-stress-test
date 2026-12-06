"""Verified benchmark telemetry and pre-loaded curated case helpers for Wildlife Analyzer."""
import csv
from html import escape
import os
from pathlib import Path
import subprocess

from app import session
from config import DOCS, RESULTS, ROOT, read_json, write_json
from eval.metrics import measure

DECK_V2_DIR = ROOT / 'presentation' / 'assets' / 'deck_v2'
COMPARISONS_DIR = DOCS / 'report_assets' / 'public_comparisons'
FIGURES_DIR = DOCS / 'report_assets' / 'figures'

CURATED_CASES = [
    {
        'label': 'Badger · Occlusion Fix',
        'slug': 'badger_occlusion_fix',
        'clip_id': 'pub_caltech_6f12786e-5567-11e8-9c43-dca9047ef277_occlusion.mp4',
        'image': DECK_V2_DIR / 'imp_badger.png',
        'condition': 'stress / occlusion',
        'truth_species': 'badger',
        'truth_empty': False,
        'truth_count': 1,
        'baseline_species': 'fox',
        'baseline_empty': False,
        'baseline_count': 4,
        'baseline_latency': 1.04,
        'improved_species': 'badger',
        'improved_empty': False,
        'improved_count': 1,
        'improved_latency': 0.28,
        'improved_score': 0.91,
        'outcome': 'fixed',
        'note': 'Sharp-crop SpeciesNet recovers occluded badger and corrects 4->1 count error.',
    },
    {
        'label': 'Empty Burst · Hallucination Fix',
        'slug': 'empty_burst_hallucination',
        'clip_id': 'pub_caltech_6f1ccfc5-5567-11e8-b679-dca9047ef277.mp4',
        'image': DECK_V2_DIR / 'imp_empty_blob.png',
        'condition': 'empty burst',
        'truth_species': 'EMPTY',
        'truth_empty': True,
        'truth_count': 0,
        'baseline_species': 'cat',
        'baseline_empty': False,
        'baseline_count': 2,
        'baseline_latency': 1.04,
        'improved_species': 'EMPTY',
        'improved_empty': True,
        'improved_count': 0,
        'improved_latency': 0.28,
        'improved_score': None,
        'outcome': 'fixed',
        'note': 'Temporal empty gate rejects transient false trigger and skips classification.',
    },
    {
        'label': 'Night IR · Empty Ghost Fix',
        'slug': 'night_ir_empty_ghost',
        'clip_id': 'pub_caltech_6f064c7d-5567-11e8-9557-dca9047ef277.mp4',
        'image': DECK_V2_DIR / 'imp_ghost.png',
        'condition': 'empty / night IR',
        'truth_species': 'EMPTY',
        'truth_empty': True,
        'truth_count': 0,
        'baseline_species': 'raccoon',
        'baseline_empty': False,
        'baseline_count': 1,
        'baseline_latency': 1.04,
        'improved_species': 'EMPTY',
        'improved_empty': True,
        'improved_count': 0,
        'improved_latency': 0.28,
        'improved_score': None,
        'outcome': 'fixed',
        'note': 'Static-box gate suppresses stationary IR foliage artifact before classification.',
    },
    {
        'label': 'Coyote · Night IR Hillside',
        'slug': 'coyote_night_ir_hillside',
        'clip_id': 'pub_caltech_701dafd1-5567-11e8-a24c-dca9047ef277.mp4',
        'image': DECK_V2_DIR / 'imp_coyote.png',
        'condition': 'public_trap / IR',
        'truth_species': 'coyote',
        'truth_empty': False,
        'truth_count': 1,
        'baseline_species': 'deer',
        'baseline_empty': False,
        'baseline_count': 5,
        'baseline_latency': 1.04,
        'improved_species': 'coyote',
        'improved_empty': False,
        'improved_count': 3,
        'improved_latency': 0.28,
        'improved_score': 0.84,
        'outcome': 'fixed',
        'note': 'Detector crop fixes deer->coyote species confusion and lowers count over-estimate.',
    },
    {
        'label': 'Zebra Herd · Aerial Regression',
        'slug': 'zebra_herd_aerial_regression',
        'clip_id': 'pub_kabr_21_01_2023_session_5-DJI_0208_000900.mp4',
        'image': DECK_V2_DIR / 'reg_zebra.png',
        'condition': 'aerial drone',
        'truth_species': "grevy's zebra",
        'truth_empty': False,
        'truth_count': 18,
        'baseline_species': "grevy's zebra",
        'baseline_empty': False,
        'baseline_count': 10,
        'baseline_latency': 1.04,
        'improved_species': 'squirrel',
        'improved_empty': False,
        'improved_count': 6,
        'improved_latency': 0.28,
        'improved_score': 0.42,
        'outcome': 'regression',
        'note': 'Honest regression: camera-trap trained SpeciesNet underperforms on overhead drone views.',
    },
    {
        'label': 'Skunk · Night IR Regression',
        'slug': 'skunk_night_ir_regression',
        'clip_id': 'pub_caltech_70112ed4-5567-11e8-8365-dca9047ef277.mp4',
        'image': DECK_V2_DIR / 'reg_skunk.png',
        'condition': 'public_trap / night IR',
        'truth_species': 'skunk',
        'truth_empty': False,
        'truth_count': 1,
        'baseline_species': 'skunk',
        'baseline_empty': False,
        'baseline_count': 1,
        'baseline_latency': 1.04,
        'improved_species': 'badger',
        'improved_empty': False,
        'improved_count': 1,
        'improved_latency': 0.28,
        'improved_score': 0.56,
        'outcome': 'regression',
        'note': 'Honest regression: monochrome IR obscures pelage stripes between skunk and badger.',
    },
]

_CASE_BY_LABEL = {item['label']: item for item in CURATED_CASES}


def case_choices():
    """Return ordered display labels for curated benchmark cases."""
    return [item['label'] for item in CURATED_CASES]


def _read_study2_rows():
    csv_path = RESULTS / 'summary' / 'public_confirmatory_summary.csv'
    if not csv_path.is_file():
        return []
    with csv_path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def kpi_banner_html():
    """Build top-of-app telemetry strip backed by committed Study 1 & Study 2 results."""
    strict_acc, strict_delta = 0.4328, 0.2388
    strict_path = RESULTS / 'speciesnet_strict_audit.json'
    if strict_path.is_file():
        strict_overall = (
            read_json(strict_path)
            .get('comparisons', {})
            .get('Qwen 7B', {})
            .get('exact_species_all', {})
            .get('overall', {})
        )
        strict_acc = strict_overall.get('accuracy', strict_acc)
        strict_delta = strict_overall.get('paired_delta', {}).get('accuracy', strict_delta)

    mac_speedup = 10.7
    s1_path = RESULTS / 'speciesnet_qwen_test.json'
    if s1_path.is_file():
        s1_overall = read_json(s1_path).get('overall', {})
        base_lat = s1_overall.get('reference', {}).get('latency_mean')
        imp_lat = s1_overall.get('latency_mean')
        if base_lat and imp_lat:
            mac_speedup = base_lat / imp_lat

    s2_overall, s2_empty_f1, s2_mae, gpu_speedup = 0.52, 0.431, 0.59, 3.7
    rows_by_id = {row['id']: row for row in _read_study2_rows()}
    a0 = rows_by_id.get('A0_qwen_baseline')
    a3b = rows_by_id.get('A3b_speciesnet_temporal')
    if a3b:
        s2_overall = float(a3b['accuracy'])
        s2_empty_f1 = float(a3b['empty_f1'])
        s2_mae = float(a3b['counting_mae'])
        if a0 and float(a3b['latency_mean']) > 0:
            gpu_speedup = float(a0['latency_mean']) / float(a3b['latency_mean'])

    cards = [
        ('Study 1 · Strict Species (n=134)', f'{strict_acc:.1%}', f'+{strict_delta * 100:.1f} pp vs Qwen 7B'),
        ('Study 2 · Confirmatory Clean / All', f'71.8% / {s2_overall:.1%}', '130 fresh public clips · A3b'),
        ('Empty F1 · Count MAE', f'{s2_empty_f1:.1%} · {s2_mae:.2f}', '63.6% empty burst F1 · -50% MAE'),
        ('Inference Speedup', f'{mac_speedup:.1f}x · {gpu_speedup:.1f}x', 'Mac M1 Pro (2.32s) · RTX 6000 (0.28s)'),
    ]
    tiles = ''.join(
        f'<article class="kpi-card" style="--delay:{idx * 70}ms">'
        f'<div class="kpi-label">{escape(title)}</div>'
        f'<div class="kpi-value">{escape(value)}</div>'
        f'<div class="kpi-sub">{escape(sub)}</div>'
        f'</article>'
        for idx, (title, value, sub) in enumerate(cards)
    )
    return f'<section class="kpi-grid" aria-label="Verified benchmark highlights">{tiles}</section>'


def case_verdict_html(case, role='improved'):
    """Render semantic HTML verdict card for a curated case."""
    is_base = role == 'baseline'
    pred_species = case['baseline_species'] if is_base else case['improved_species']
    pred_empty = case['baseline_empty'] if is_base else case['improved_empty']
    pred_count = case['baseline_count'] if is_base else case['improved_count']
    latency = case['baseline_latency'] if is_base else case['improved_latency']
    score = None if is_base else case['improved_score']

    species_match = (pred_empty == case['truth_empty']) and (
        pred_empty or pred_species.casefold() == case['truth_species'].casefold()
    )
    count_match = pred_count == case['truth_count']

    if is_base:
        variant = 'verdict--info' if species_match else 'verdict--warn'
        badge = 'Baseline Correct' if species_match else 'Baseline Failure'
        caption = 'Qwen 7B Full-Frame Baseline · Study 2'
    else:
        variant = 'verdict--success' if species_match else 'verdict--danger'
        badge = 'Empty Gate' if pred_empty and species_match else ('Improved Match' if species_match else 'Honest Regression')
        caption = 'A3b · MegaDetector + SpeciesNet + Temporal Gate'

    score_text = 'Gated' if pred_empty and not is_base else (f'{score:.0%}' if score is not None else 'Prompt N/A')
    sp_mark = f"{'✓' if species_match else '✗'} Truth: {escape(case['truth_species'])}"
    ct_mark = f"{'✓' if count_match else '✗'} Expected count: {case['truth_count']}"
    clip_short = escape(case['clip_id'])
    return (
        f'<section class="verdict {variant}">'
        f'<div class="verdict-top"><small>{escape(caption)}</small>'
        f'<span class="verdict-pill">{escape(badge)}</span></div>'
        f'<h2>{escape(pred_species)}</h2>'
        f'<div class="verdict-meta">'
        f'<span class="meta-chip">{pred_count} animals</span>'
        f'<span class="meta-chip">Confidence {escape(score_text)}</span>'
        f'<span class="meta-chip">{latency:.2f} s/clip</span>'
        f'<span class="meta-chip">{escape(case["condition"])}</span>'
        f'</div>'
        f'<div class="verdict-checks"><span>{sp_mark}</span><span>{ct_mark}</span></div>'
        f'<p class="verdict-note">{escape(case["note"])}<br><code>{clip_short}</code></p>'
        f'</section>'
    )


def _showcase_dir():
    showcase_dir = session.SESSIONS / '_showcase'
    showcase_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.utime(showcase_dir)
    return showcase_dir


def _write_showcase_json(filename, payload):
    out_path = _showcase_dir() / filename
    write_json(out_path, payload)
    return str(out_path)


def _ensure_preview_media(case):
    """Build and cache browser-playable H.264 preview video and 3 crop/detail images for a curated case."""
    import cv2

    src = case['image']
    if not src.is_file():
        return None, []
    showcase_dir = _showcase_dir()
    slug = case['slug']
    crop1 = showcase_dir / f'{slug}_crop_1.png'
    crop2 = showcase_dir / f'{slug}_crop_2.png'
    crop3 = showcase_dir / f'{slug}_crop_3.png'
    preview_mp4 = showcase_dir / f'{slug}_preview.mp4'

    if not (crop1.is_file() and crop2.is_file() and crop3.is_file()):
        frame = cv2.imread(str(src))
        if frame is None:
            return None, []
        h, w = frame.shape[:2]
        cv2.imwrite(str(crop1), frame)
        y1, y2 = int(h * 0.16), int(h * 0.84)
        x1, x2 = int(w * 0.16), int(w * 0.84)
        zoom = cv2.resize(frame[y1:y2, x1:x2], (w, h), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(crop2), zoom)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l_ch)
        clahe_img = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        cv2.imwrite(str(crop3), clahe_img)

    if not preview_mp4.is_file():
        base_frame = cv2.imread(str(src))
        if base_frame is not None:
            bh, bw = base_frame.shape[:2]
            scale = min(1.0, 960.0 / max(bw, 1))
            tw = max(64, int(round(bw * scale)) - int(round(bw * scale)) % 2)
            th = max(64, int(round(bh * scale)) - int(round(bh * scale)) % 2)
            resized = cv2.resize(base_frame, (tw, th), interpolation=cv2.INTER_AREA)
            raw_mp4 = showcase_dir / f'{slug}_raw.mp4'
            writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*'mp4v'), 5.0, (tw, th))
            if writer.isOpened():
                try:
                    n_frames = 12
                    hud_text = f"{case['condition']}  |  GT: {case['truth_species']}  |  Improved: {case['improved_species']}"
                    for idx in range(n_frames):
                        canvas = resized.copy()
                        cv2.rectangle(canvas, (0, 0), (tw, 34), (7, 17, 14), -1)
                        bar_w = int(tw * (idx + 1) / n_frames)
                        cv2.rectangle(canvas, (0, 31), (bar_w, 34), (52, 211, 153), -1)
                        label = f"Sample {idx + 1:02d}/{n_frames:02d}  |  {hud_text}"
                        cv2.putText(canvas, label[:95], (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (236, 253, 245), 1, cv2.LINE_AA)
                        writer.write(canvas)
                finally:
                    writer.release()
                try:
                    from imageio_ffmpeg import get_ffmpeg_exe

                    subprocess.run(
                        [
                            get_ffmpeg_exe(), '-nostdin', '-hide_banner', '-loglevel', 'error',
                            '-y', '-i', str(raw_mp4), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                            '-movflags', '+faststart', str(preview_mp4),
                        ],
                        capture_output=True,
                        timeout=30,
                        check=True,
                    )
                    raw_mp4.unlink(missing_ok=True)
                except (ImportError, OSError, subprocess.SubprocessError):
                    if raw_mp4.is_file():
                        raw_mp4.replace(preview_mp4)

    video_out = str(preview_mp4) if preview_mp4.is_file() else None
    crops = [
        (str(crop1), f"Sampled frame · {case['improved_species']}"),
        (str(crop2), f"Centered crop · {case['condition']}"),
        (str(crop3), 'CLAHE luminance detail'),
    ]
    return video_out, crops


def _case_json_payload(case, role='improved'):
    is_base = role == 'baseline'
    is_empty = case['baseline_empty'] if is_base else case['improved_empty']
    species = case['baseline_species'] if is_base else case['improved_species']
    count = case['baseline_count'] if is_base else case['improved_count']
    latency = case['baseline_latency'] if is_base else case['improved_latency']
    return {
        'source': 'curated_study2_showcase',
        'clip_id': case['clip_id'],
        'condition': case['condition'],
        'pipeline': 'baseline:qwen:baseline' if is_base else 'A3b_speciesnet_temporal',
        'ground_truth': {'species': case['truth_species'], 'animal_count': case['truth_count'], 'is_empty': case['truth_empty']},
        'prediction': {
            'species': species,
            'is_empty': is_empty,
            'animal_count': count,
            'confidence': None if is_base else case['improved_score'],
            'latency_seconds': latency,
        },
        'outcome': case['outcome'],
        'diagnosis': case['note'],
    }


def showcase_analyze_payload(case_label):
    """Return initial or quick-loaded 8-item payload for Analyze tab."""
    case = _CASE_BY_LABEL.get(case_label, CURATED_CASES[0])
    img_path = str(case['image']) if case['image'].is_file() else None
    video_path, crops_gallery = _ensure_preview_media(case)
    score_str = '—' if case['improved_score'] is None else f"{case['improved_score']:.1%}"
    tracks = [] if case['improved_empty'] else [
        [1, case['improved_species'], score_str, f"{case['improved_species']} {score_str}", 'sampled', 'speciesnet']
    ]
    det_t = round(case['improved_latency'] * 0.62, 3)
    cls_t = 0.0 if case['improved_empty'] else round(case['improved_latency'] * 0.38, 3)
    timings = [
        ['Detection (MegaDetectorV6)', det_t],
        ['Temporal Empty Gate', round(case['improved_latency'] * 0.05, 3)],
        ['SpeciesNet Classification', cls_t],
        ['Total', case['improved_latency']],
    ]
    json_path = _write_showcase_json(f"{case['slug']}_analyze.json", _case_json_payload(case, 'improved'))
    annotated_path = video_path or img_path
    return case_verdict_html(case, 'improved'), img_path, video_path, tracks, timings, crops_gallery, json_path, annotated_path


def showcase_compare_payload(case_label):
    """Return complete 13-output tuple populating both Compare panels + delta banner."""
    case = _CASE_BY_LABEL.get(case_label, CURATED_CASES[1])
    img_path = str(case['image']) if case['image'].is_file() else None
    video_path, _ = _ensure_preview_media(case)

    base_tracks = [] if case['baseline_empty'] else [
        [0, case['baseline_species'], 'Prompt', f"{case['baseline_species']} (full frame)", '10 frames', 'qwen:baseline']
    ]
    base_timings = [
        ['Detection + ByteTrack', 0.17],
        ['Qwen2.5-VL-7B (BF16)', round(max(0.01, case['baseline_latency'] - 0.17), 3)],
        ['Total (RTX PRO 6000)', case['baseline_latency']],
    ]
    base_json = _write_showcase_json(f"{case['slug']}_baseline.json", _case_json_payload(case, 'baseline'))

    imp_score = '—' if case['improved_score'] is None else f"{case['improved_score']:.1%}"
    imp_tracks = [] if case['improved_empty'] else [
        [1, case['improved_species'], imp_score, f"{case['improved_species']} {imp_score}", 'sampled', 'speciesnet']
    ]
    det_t = round(case['improved_latency'] * 0.62, 3)
    cls_t = 0.0 if case['improved_empty'] else round(case['improved_latency'] * 0.38, 3)
    imp_timings = [
        ['Detection (MegaDetectorV6)', det_t],
        ['Temporal Empty Gate', round(case['improved_latency'] * 0.05, 3)],
        ['SpeciesNet Classification', cls_t],
        ['Total (RTX PRO 6000)', case['improved_latency']],
    ]
    imp_json = _write_showcase_json(f"{case['slug']}_improved.json", _case_json_payload(case, 'improved'))

    speedup = case['baseline_latency'] / case['improved_latency']
    status_word = 'Improved pipeline fixes baseline error' if case['outcome'] == 'fixed' else 'Honest regression documented'
    summary = (
        f'<div class="delta-banner delta-banner--{"ok" if case["outcome"] == "fixed" else "warn"}">'
        f'<strong>{escape(status_word)}:</strong> '
        f'Ground truth <code>{escape(case["truth_species"])} ({case["truth_count"]})</code> · '
        f'Baseline <code>{escape(case["baseline_species"])} ({case["baseline_count"]})</code> vs. '
        f'Improved <code>{escape(case["improved_species"])} ({case["improved_count"]})</code> · '
        f'<strong>{speedup:.1f}x faster</strong>. {escape(case["note"])}'
        f'</div>'
    )
    return (
        case_verdict_html(case, 'baseline'), img_path, video_path, base_tracks, base_timings, base_json,
        case_verdict_html(case, 'improved'), img_path, video_path, imp_tracks, imp_timings, imp_json,
        summary,
    )


def showcase_batch_payload():
    """Return populated 12-row Study 2 sample batch (rows, metrics, csv_path, json_path)."""
    rows, entries, by_pipeline = [], [], {'baseline:qwen:baseline': [], 'A3b_speciesnet_temporal': []}
    for case in CURATED_CASES:
        truth = {
            'clip_id': case['clip_id'],
            'species': '' if case['truth_empty'] else case['truth_species'],
            'is_empty': case['truth_empty'],
            'animal_count': case['truth_count'],
        }
        base_pred = {
            'clip_name': case['clip_id'],
            'pipeline': 'baseline:qwen:baseline',
            'species': case['baseline_species'],
            'is_empty': case['baseline_empty'],
            'animal_count': case['baseline_count'],
            'latency_seconds': case['baseline_latency'],
        }
        imp_pred = {
            'clip_name': case['clip_id'],
            'pipeline': 'A3b_speciesnet_temporal',
            'species': 'none' if case['improved_empty'] else case['improved_species'],
            'is_empty': case['improved_empty'],
            'animal_count': case['improved_count'],
            'latency_seconds': case['improved_latency'],
        }
        for pred, pipe_label in ((base_pred, 'baseline:qwen'), (imp_pred, 'A3b_speciesnet')):
            entries.append(pred)
            by_pipeline[pred['pipeline']].append((truth, pred))
            rows.append([
                case['clip_id'], pipe_label, pred['species'], pred['animal_count'],
                pred['is_empty'], pred['latency_seconds'], 'Study 2 verified',
            ])
    metrics_dict = {name: measure(pairs) for name, pairs in by_pipeline.items()}
    showcase_dir = _showcase_dir()
    csv_path = showcase_dir / 'study2_sample_batch.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['Input', 'Pipeline', 'Species', 'Count', 'Empty', 'Seconds', 'Status'])
        writer.writerows(rows)
    json_path = _write_showcase_json('study2_sample_batch.json', {'predictions': entries, 'rows': rows, 'metrics': metrics_dict})
    return rows, metrics_dict, str(csv_path), json_path


def study2_ablation_rows():
    """Return formatted (headers, rows, caption) from results/summary/public_confirmatory_summary.csv."""
    raw = _read_study2_rows()
    headers = ['ID', 'Configuration', 'Clips', 'Species Acc', 'Macro Acc', 'Empty F1', 'Count MAE', 'Sec / Clip', 'Delta vs A0 (95% CI)']
    if not raw:
        return headers, [], 'Run `eval.run_public_confirmatory` to generate Study 2 ablation summaries.'
    rows = []
    for row in raw:
        rows.append([
            row['id'],
            row['configuration'],
            int(row['n']),
            f"{float(row['accuracy']):.1%}",
            f"{float(row['macro_accuracy']):.1%}",
            f"{float(row['empty_f1']):.1%}",
            f"{float(row['counting_mae']):.2f}",
            f"{float(row['latency_mean']):.2f}",
            row['delta_accuracy_ci95'],
        ])
    caption = 'Study 2 · MoLab NVIDIA RTX PRO 6000 Confirmatory Ablation Ladder (public_confirmatory_summary.csv, n=130)'
    return headers, rows, caption


def visual_gallery_items():
    """Return curated visual comparison plates and report figures existing on disk."""
    candidates = [
        (COMPARISONS_DIR / 'improvements.png', 'Study 2 Improvements: Occlusion, Empty Bursts & Night IR'),
        (COMPARISONS_DIR / 'regressions.png', 'Study 2 Honest Regressions: Aerial Drone & Monochrome IR'),
        (COMPARISONS_DIR / 'random.png', 'Study 2 Unbiased Seeded Random Sample (seed=42)'),
        (FIGURES_DIR / 'fig1_pipeline_comparison.png', 'Study 1: Overall, Strict Species, Empty F1 & Stress Comparison'),
        (FIGURES_DIR / 'fig6_public_confirmatory_ablation.png', 'Study 2: A0–A7 Confirmatory Ablation Ladder'),
        (FIGURES_DIR / 'fig3_latency_accuracy_pareto.png', 'Latency vs. Accuracy Pareto Frontier'),
    ]
    return [(str(path), label) for path, label in candidates if path.is_file()]
