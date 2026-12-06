"""Render annotated stills and continuous local previews with stable track colors."""
from bisect import bisect_left
from html import escape
import logging
from pathlib import Path

from common.video_io import VIDEO_TYPES
from config import settings, write_json

COLORS = [(123, 204, 65), (255, 187, 62), (130, 172, 252), (115, 117, 250), (210, 143, 223)]


def verdict(result, species='', expected_count=None):
    label = 'EMPTY' if result.is_empty else result.species
    low = result.species == 'uncertain' or result.confidence == 'low'
    caption = ('Uncertain' if low else 'Detection gate' if result.is_empty else 'Prediction')
    variant = 'verdict--warn' if low else ('verdict--info' if result.is_empty else 'verdict--success')
    confidence = f'{result.confidence:.0%}' if isinstance(result.confidence, float) else result.confidence or '—'
    validation = []
    if species and species.strip():
        observed = 'empty' if result.is_empty else result.species
        wanted = species.casefold().strip()
        correct = wanted == observed.casefold() or (result.is_empty and wanted == 'none')
        validation.append(f"{'✓' if correct else '✗'} Expected species: {escape(species)}")
    if expected_count is not None:
        validation.append(f"{'✓' if expected_count == result.animal_count else '✗'} Expected count: {expected_count:g}")
    flags = [name for key, name in [('night_ir', 'Night / IR'), ('sahi_triggered', 'SAHI used'),
                                     ('vlm_fallback_used', 'Qwen fallback'), ('person_detected', 'Person detected'),
                                     ('parse_error', 'Invalid model response')] if result.flags.get(key)]
    status = ' · '.join(escape(flag) for flag in flags)
    warning = ''.join(f'<li>{escape(message)}</li>' for message in result.warnings)
    checks_html = f'<div class="verdict-checks"><span>{"</span><span>".join(validation)}</span></div>' if validation else ''
    status_html = f'<p class="verdict-note">{status}</p>' if status else ''
    return (f'<section class="verdict {variant}">'
            f'<div class="verdict-top"><small>{caption}</small>'
            f'<span class="verdict-pill">{escape(result.pipeline)}</span></div>'
            f'<h2>{escape(label)}</h2>'
            f'<div class="verdict-meta">'
            f'<span class="meta-chip">{result.animal_count} animals</span>'
            f'<span class="meta-chip">Confidence {escape(confidence)}</span>'
            f'<span class="meta-chip">{result.timings["total"]:.2f} s</span>'
            f'</div>'
            f'{checks_html}{status_html}'
            f'<ul>{warning}</ul></section>')


def track_table(result):
    return [[track.track_id, track.species, '—' if track.confidence is None else f'{track.confidence:.1%}',
             ', '.join(f'{name} {score:.1%}' for name, score in track.top3), track.n_frames, track.source]
            for track in result.tracks]


def draw_track(frame, track, coordinates):
    import cv2

    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (int(value * dimension) for value, dimension in zip(coordinates, (width, height, width, height)))
    color = COLORS[track.track_id % len(COLORS)]
    score = f' {track.confidence:.0%}' if track.confidence is not None else ''
    text = f'#{track.track_id} {track.species}{score}'
    origin = (x1, max(14, y1 - 5))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def annotated_frames(result, detection):
    if result.flags['person_detected'] or not detection['frames']:
        return []
    frames = {index: frame.copy() for index, frame in detection['frames'].items()}
    for track in result.tracks:
        for box in track.boxes:
            frame = frames.get(box['frame'])
            if frame is not None:
                draw_track(frame, track, box['xyxy'])
    representative = max(frames, key=lambda index: sum(box['frame'] == index for track in result.tracks for box in track.boxes))
    return list(frames.values()), frames[representative]


def video_annotations(index, samples, boxes, fps):
    position = bisect_left(samples, index)
    if position < len(samples) and samples[position] == index:
        return boxes[index]
    nearby = samples[max(0, position - 1):position + 1]
    closest = min(nearby, key=lambda sample: abs(sample - index))
    annotations = dict(boxes[closest]) if abs(closest - index) <= 0.15 * fps else {}
    if len(nearby) == 2:
        left, right = nearby
        if right - left <= fps:
            fraction = (index - left) / (right - left)
            for track in boxes[left].keys() & boxes[right].keys():
                annotations[track] = tuple(a + fraction * (b - a) for a, b in zip(boxes[left][track], boxes[right][track]))
    return annotations


def write_preview(source, output, result, samples):
    import cv2
    from imageio_ffmpeg import write_frames

    tracks = {track.track_id: track for track in result.tracks}
    boxes = {index: {} for index in samples}
    for track in result.tracks:
        for box in track.boxes:
            if box['frame'] in boxes:
                boxes[box['frame']][track.track_id] = box['xyxy']

    capture = cv2.VideoCapture(str(source))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        ok, frame = capture.read()
        if not ok or not 0 < fps < 1000:
            raise OSError('Could not decode the source video for playback.')
        cap = max(1, int(fps * settings()['app']['max_duration_s']))
        height, width = frame.shape[:2]
        scale = min(1, 960 / max(height, width))
        size = tuple(max(2, 2 * round(dimension * scale / 2)) for dimension in (width, height))
        encoder = write_frames(str(output), size, pix_fmt_in='bgr24', fps=fps, codec='libx264',
                               macro_block_size=1, output_params=['-preset', 'veryfast', '-movflags', '+faststart'])
        try:
            next(encoder)
            for index in range(cap):
                if frame.shape[1::-1] != size:
                    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                for track_id, coordinates in video_annotations(index, samples, boxes, fps).items():
                    draw_track(frame, tracks[track_id], coordinates)
                encoder.send(frame)
                if index + 1 < cap:
                    ok, frame = capture.read()
                    if not ok:
                        break
        finally:
            encoder.close()
    finally:
        capture.release()
    if not output.is_file() or not output.stat().st_size:
        raise OSError('The encoder did not produce a preview.')


def media_files(result, detection, folder, source, *, allow_person_preview=False):
    import cv2

    rendered = annotated_frames(result, detection)
    is_video = Path(result.clip_name).suffix.lower() in VIDEO_TYPES
    if not rendered and not (allow_person_preview and is_video and detection['frames']):
        return None, None, None
    still = None
    if rendered:
        _, representative = rendered
        still = str(folder / 'annotated-frame.png')
        if not cv2.imwrite(still, representative):
            raise OSError('Could not save the annotated frame.')
    if not is_video:
        return still, None, still
    preview = folder / 'preview.mp4'
    try:
        write_preview(source, preview, result, sorted(detection['frames']))
    except (ImportError, OSError, RuntimeError, cv2.error):
        logging.exception('Preview encoding failed for %s', result.clip_name)
        preview.unlink(missing_ok=True)
        result.warnings.append('Video preview could not be created.')
        return still, None, still
    return still, str(preview), str(preview)


def result_download(result, folder):
    output = Path(folder) / 'result.json'
    write_json(output, result.to_json())
    return str(output)
