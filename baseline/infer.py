"""Paper-style Qwen recognition and SA-FARI counting for arbitrary local input."""
from time import perf_counter

from baseline.detector_tracker import track_frames
from baseline.parse_output import parse_output
from baseline.prompts import build_prompt
from common.detection import flags, scan, track_boxes
from common.schema import ClipResult, TrackResult
from common.video_io import rgb_image
from config import CONFIGS, read_json


def analyze_clip_baseline(media, models, vocab, prompt, config, progress, detection=None):
    started = perf_counter()
    shared_detection = detection is not None
    detection = detection or scan(media, models, config, progress)
    tracking_started = perf_counter()
    tracks, maximum = track_frames(detection['detections'], config['baseline_detector_confidence'])
    count = maximum if media.image else len(tracks)
    tracking = perf_counter() - tracking_started
    progress(0.62, 'Preparing Qwen and full frames')
    loaded = perf_counter()
    vlm = models.get_vlm()
    load_seconds = perf_counter() - loaded
    frames_started = perf_counter()
    frame_count = min(config['vlm_frames'], config['app']['max_frames'])
    images = [rgb_image(frame, config['vlm_long_side']) for _, frame in media.sample(frame_count)]
    prep = perf_counter() - frames_started
    cues = CONFIGS / 'p2_cues.json'
    input_prompt = build_prompt(prompt, vocab.labels, read_json(cues) if cues.is_file() and prompt == 'p2' else [])
    progress(0.75, 'Running Qwen 7B')
    inference_started = perf_counter()
    text, memory = vlm.predict(input_prompt, images)
    qwen_time = perf_counter() - inference_started
    models.peak_vlm_gb = memory
    prediction = parse_output(text, vocab.aliases(), allow_empty=prompt != 'baseline')
    result_flags = flags(detection)
    result_flags['parse_error'] = prediction['parse_error']
    species = prediction['species'] or 'uncertain'
    labels = [TrackResult(track_id, 'unclassified', None, [], len(observations), int(observations[0][0]),
                          int(observations[-1][0]), 'detector', track_boxes(observations, detection['frames']))
              for track_id, observations in tracks.items()]
    warnings = media.warnings + detection['warnings']
    if prediction['parse_error']:
        warnings.append('Qwen did not return a valid label and confidence tag.')
    if prompt == 'baseline':
        warnings.append('The plain paper prompt requires a species choice, including on empty input.')
    snapshot = {'model': 'qwen', 'prompt': prompt, 'detection_threshold': config['baseline_detector_confidence'],
                'detector_frames': len(detection['frames']), 'detector_fps': config['app']['detector_fps'],
                'vlm_frames': len(images), 'image_long_side': config['vlm_long_side'], 'seed': config['seed'],
                'active_labels': list(vocab.labels), 'shared_detection': shared_detection}
    elapsed = perf_counter() - started + (detection['elapsed'] if shared_detection else 0)
    progress(1, 'Complete')
    return ClipResult(f'baseline:qwen:{prompt}', media.path.name, prediction['is_empty'], species, count,
                      labels, result_flags, {'detection': detection['elapsed'], 'tracking': tracking, 'frames': prep,
                                              'model_load': load_seconds, 'vlm': qwen_time, 'total': elapsed},
                      snapshot, warnings, prediction['confidence']), detection
