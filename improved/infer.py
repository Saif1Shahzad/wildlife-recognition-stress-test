"""Run the measured detector/crop classifier with optional application stages."""
from dataclasses import asdict, dataclass
from math import hypot
from time import perf_counter

from baseline.detector_tracker import track_frames
from common.detection import flags, scan, track_boxes
from common.schema import ClipResult, TrackResult
from config import CONFIGS, read_json
from improved.detector_stage import candidate_tracks
from improved.track_aggregation import aggregate_votes, ranked_crops
from improved.vlm_fallback import prompt_for


@dataclass(frozen=True)
class Options:
    classifier: str = 'speciesnet'
    cascade: bool = True
    sahi: bool = False
    enhance_ir: bool = False
    vlm_fallback: bool = False
    merge_tracks: bool = False
    empty_threshold: float = 0.4
    unknown_threshold: float = 0.20
    crop_count: int = 5

    @classmethod
    def from_config(cls, config, **changes):
        tuned = config['tuned']
        return cls(**({'empty_threshold': tuned['empty_threshold'], 'crop_count': tuned['crops_per_track'],
                        'unknown_threshold': config['app']['unknown_threshold']} | changes))


def merge_close_tracks(tracks, frames):
    merged = {}
    for track, items in sorted(tracks.items(), key=lambda pair: pair[1][0][0]):
        start, start_box = items[0]
        h, w = frames[start].shape[:2]
        cx = (start_box[0] + start_box[2]) / 2
        cy = (start_box[1] + start_box[3]) / 2
        choices = []
        for last_id, observations in merged.items():
            finish, box = observations[-1]
            distance = hypot(cx - (box[0] + box[2]) / 2, cy - (box[1] + box[3]) / 2)
            if 0 < start - finish <= 15 and distance < 0.15 * hypot(w, h):
                choices.append((distance, last_id))
        if choices:
            merged[min(choices)[1]].extend(items)
        else:
            merged[track] = list(items)
    return merged


def enhance(image):
    import cv2
    import numpy as np
    from PIL import Image

    lab = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


def analyze_clip_improved(media, models, vocab, config, options, progress):
    started = perf_counter()
    observed = scan(media, models, config, progress, sahi=options.sahi)
    result_flags = flags(observed)
    stage = perf_counter()
    progress(0.52, 'Tracking detections')
    tracks, maximum = candidate_tracks(observed['detections'], options.empty_threshold)
    if media.image:
        index, detections = observed['detections'][0]
        tracks = {i + 1: [(index, box[:4])] for i, box in enumerate(detections)
                  if box[4] >= options.empty_threshold}
    if options.merge_tracks and not media.image:
        tracks = merge_close_tracks(tracks, observed['frames'])
    if maximum == 0 and not options.cascade:
        index = next(iter(observed['frames']))
        h, w = observed['frames'][index].shape[:2]
        tracks = {0: [(index, [0, 0, w, h])]}
    timings = {'detection': observed['elapsed'], 'tracking': perf_counter() - stage, 'crops': 0.0,
               'classification': 0.0, 'vlm': 0.0, 'model_load': 0.0}
    warnings = media.warnings + observed['warnings']
    snapshot = {**asdict(options), 'seed': config['seed'], 'active_labels': list(vocab.labels),
                'native_speciesnet': vocab.native_speciesnet,
                'detector_frames': len(observed['frames']), 'detector_fps': config['app']['detector_fps'],
                'count_method': 'max' if media.image else ('tracks' if options.merge_tracks else config['tuned']['count_method'])}
    if not maximum and options.cascade:
        timings['total'] = perf_counter() - started
        progress(1, 'Complete')
        return ClipResult('improved', media.path.name, True, 'none', 0, [], result_flags,
                          timings, snapshot, warnings), observed, []
    stage = perf_counter()
    progress(0.59, 'Selecting animal crops')
    padding = 0.0 if options.classifier == 'speciesnet' else config['tuned']['padding']
    snapshot['crop_padding'] = padding
    crops = ranked_crops(tracks, observed['frames'], padding, options.crop_count)
    if options.enhance_ir and observed['night']:
        crops = {track: [enhance(image) for image in images] for track, images in crops.items()}
    timings['crops'] = perf_counter() - stage
    classifier = None
    template = config['tuned']['template']
    if crops:
        stage = perf_counter()
        classifier = models.get_classifier(options.classifier, vocab, template)
        timings['model_load'] += perf_counter() - stage
    results, votes = [], []
    gallery = []
    cues_path = CONFIGS / 'p2_cues.json'
    cues = read_json(cues_path) if options.vlm_fallback and cues_path.exists() else []
    for number, (track, images) in enumerate(crops.items()):
        progress(0.65 + 0.26 * number / len(crops), 'Classifying animal tracks')
        stage = perf_counter()
        scores = classifier.probabilities(images, template).mean(axis=0)
        best = scores.argsort()[-3:][::-1]
        candidates = [(classifier.labels[i], float(scores[i])) for i in best]
        label, confidence = candidates[0]
        source = options.classifier
        timings['classification'] += perf_counter() - stage
        secure = confidence >= options.unknown_threshold
        if options.vlm_fallback and not secure and len(candidates) >= 2:
            progress(0.73 + 0.21 * number / len(crops), 'Checking an uncertain track with Qwen')
            stage = perf_counter()
            vlm = models.get_vlm()
            timings['model_load'] += perf_counter() - stage
            names = [k for k, _ in candidates]
            cropped = [img.copy() for img in images[:2]]
            for crop in cropped:
                crop.thumbnail((384, 384))
            stage = perf_counter()
            reply, models.peak_vlm_gb = vlm.predict(prompt_for(names, cues, False, require_confidence=True), cropped)
            timings['vlm'] += perf_counter() - stage
            result_flags['vlm_fallback_used'] = True
            letter, _, tag = reply.strip().upper().partition('|')
            selected = dict(zip('ABC', candidates)).get(letter.strip())
            if selected is not None and tag.strip() == 'HIGH':
                label, confidence = selected
                source, secure = 'vlm_fallback', True
            elif selected is None or tag.strip() not in {'HIGH', 'LOW'}:
                result_flags['parse_error'] = True
        if secure:
            votes.append((label, confidence))
        observations = tracks[track]
        results.append(TrackResult(track, label if secure else 'uncertain', confidence, candidates, len(observations),
                                   int(observations[0][0]), int(observations[-1][0]), source,
                                   track_boxes(observations, observed['frames'])))
        gallery.extend((image, f'Track {track}') for image in images[:1])
    species, confidence = aggregate_votes(votes)
    if confidence is None and results:
        confidence = max(r.confidence for r in results)
    count = maximum if snapshot['count_method'] == 'max' else (len(tracks) if maximum else 0)
    if not maximum:
        warnings.append('Empty gate disabled. The full frame was offered to the classifier without a tracked animal.')
    if species is None:
        warnings.append('The classifier could not give a confident species. Review the candidates and vocabulary.')
    timings['total'] = perf_counter() - started
    progress(1, 'Complete')
    return ClipResult('improved', media.path.name, False, species or 'uncertain', count, results, result_flags,
                      timings, snapshot, warnings, confidence), observed, ([] if observed['people'] else gallery[:12])
