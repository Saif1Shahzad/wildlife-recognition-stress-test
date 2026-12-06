"""Render only the detector-screened sampled frames, with stable track colors."""
from html import escape
from pathlib import Path
import subprocess

from config import settings, write_json

COLORS = [(123, 204, 65), (255, 187, 62), (130, 172, 252), (115, 117, 250), (210, 143, 223)]


def verdict(result, species='', expected_count=None):
    label = 'EMPTY' if result.is_empty else result.species
    low = result.species == 'uncertain' or result.confidence == 'low'
    caption = ('Uncertain' if low else 'Detection gate' if result.is_empty else 'Prediction')
    variant = 'verdict--warn' if low else ('verdict--info' if result.is_empty else 'verdict--success')
    confidence = f'{result.confidence:.0%}' if isinstance(result.confidence, float) else result.confidence or '—'
    validation = []
    if species.strip():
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


def annotated_frames(result, detection):
    import cv2

    if result.flags['person_detected']:
        return []
    frames = {index: frame.copy() for index, frame in detection['frames'].items()}
    for track in result.tracks:
        color = COLORS[track.track_id % len(COLORS)]
        for box in track.boxes:
            frame = frames.get(box['frame'])
            if frame is None:
                continue
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = (int(value * dimension) for value, dimension in zip(box['xyxy'], (w, h, w, h)))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            score = f' {track.confidence:.0%}' if track.confidence is not None else ''
            text = f'#{track.track_id} {track.species}{score}'
            cv2.putText(frame, text, (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, text, (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    representative = max(frames, key=lambda index: sum(box['frame'] == index for track in result.tracks for box in track.boxes))
    return list(frames.values()), frames[representative]


def media_files(result, detection, folder):
    import cv2

    rendered = annotated_frames(result, detection)
    if not rendered:
        return None, None, None
    frames, representative = rendered
    still = folder / 'annotated-frame.png'
    if not cv2.imwrite(str(still), representative):
        raise OSError('Could not save the annotated frame.')
    if len(frames) == 1:
        return str(still), None, str(still)
    raw = folder / 'sampled-frames.mp4'
    height, width = frames[0].shape[:2]
    size = (width - width % 2, height - height % 2)
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*'mp4v'), settings()['app']['sample_video_fps'], size)
    if not writer.isOpened():
        return str(still), None, str(still)
    try:
        for frame in frames:
            writer.write(frame[:size[1], :size[0]])
    finally:
        writer.release()
    converted = folder / 'preview.mp4'
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        subprocess.run([get_ffmpeg_exe(), '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', '-i', str(raw),
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(converted)],
                       capture_output=True, timeout=40, check=True)
    except (ImportError, OSError, subprocess.SubprocessError):
        return str(still), None, str(raw)
    raw.unlink(missing_ok=True)
    return str(still), str(converted), str(converted)


def result_download(result, folder):
    output = Path(folder) / 'result.json'
    write_json(output, result.to_json())
    return str(output)
