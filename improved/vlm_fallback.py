"""Qwen 7B morphology tie-breaker for uncertain BioCLIP tracks."""
import argparse
import hashlib
from time import perf_counter

from baseline.frame_sampling import sample_frames
from config import CONFIGS, RESULTS, read_json, settings, write_json
from dataset import CLIPS, select_rows, vocabulary
from improved.bioclip_classifier import Classifier
from improved.detector_stage import candidate_tracks
from improved.track_aggregation import aggregate_votes, ranked_crops
from models import VLM


def prompt_for(candidates, cues, aerial, require_confidence=False):
    view = ('Use the dorsal outline, legs, body proportions and shadows from a drone view.' if aerial else
            'Use muzzle, ears, body silhouette, feet and tail from the camera-trap view.')
    applicable = [cue for cue in cues if sum(name.casefold() in cue.casefold() for name in candidates) >= 2]
    output = ('Reply with the letter of your choice, a pipe, and High or Low. Example: B|Low'
              if require_confidence else 'Reply with only the letter of your choice: A, B, or C.')
    return '\n'.join(['Identify the same tracked animal across these crops. Choose one of the three candidate labels.',
                      view, 'Check shape and pattern across crops. In infrared, ignore color.', *applicable,
                      'Candidates:', *(f'{letter}. {name}' for letter, name in zip('ABC', candidates)),
                      output])


def inspect_clip(row, detector, classifier, vlm, params, cues, ceiling, router=None):
    import cv2
    from PIL import Image
    from improved.viewpoint_router import ViewpointRouter

    started = perf_counter()
    frames = detector['frames']
    tracks, maximum = candidate_tracks(frames, params['tuned']['empty_threshold'])
    if not maximum:
        return {'tracks': [], 'animal_count': 0, 'is_empty': True,
                'specialist_seconds': perf_counter() - started + detector['detection_latency_seconds']}
    sampled = dict(sample_frames(CLIPS / row['clip_id'], params['detector_frames']))
    common = params['tuned']
    crops = ranked_crops(tracks, sampled, common['padding'], common['crops_per_track'])
    mid_idx = sorted(sampled)[len(sampled) // 2]
    mid_rgb = Image.fromarray(cv2.cvtColor(sampled[mid_idx], cv2.COLOR_BGR2RGB))
    active_router = router or ViewpointRouter(classifier.model)
    aerial = active_router.is_aerial([mid_rgb], params.get('viewpoint_router', {}).get('aerial_threshold', 0.55))
    shortlist = []
    for images in crops.values():
        probs = classifier.probabilities(images, common['template']).mean(axis=0)
        indices = probs.argsort()[-3:][::-1]
        labels = [classifier.labels[i] for i in indices]
        shortlist.append((images, labels, [float(probs[i]) for i in indices]))
    elapsed = perf_counter() - started + detector['detection_latency_seconds']
    outcomes = []
    for images, labels, scores in shortlist:
        outcome = {'candidates': labels, 'probabilities': scores}
        if scores[0] < ceiling:
            cropped = [image.copy() for image in images[:2]]
            for image in cropped:
                image.thumbnail((384, 384))
            start = perf_counter()
            text, _ = vlm.predict(prompt_for(labels, cues, aerial), cropped)
            answers = dict(zip('ABC', labels))
            label = answers.get(text.strip().upper().removesuffix('.'))
            decision = {'species': label, 'parse_error': label is None}
            outcome.update(qwen=decision, raw=text, seconds=perf_counter() - start)
        outcomes.append(outcome)
    count = maximum if common['count_method'] == 'max' else len(tracks)
    return {'tracks': outcomes, 'animal_count': count, 'is_empty': False, 'aerial_routed': aerial,
            'specialist_seconds': elapsed}


def predict_from_evidence(record, cutoff, confidence_threshold):
    votes = []
    calls = 0
    seconds = record['specialist_seconds']
    for track in record['tracks']:
        names = track['candidates']
        confidence = track['probabilities'][0]
        label = names[0]
        decision = track.get('qwen') if confidence < cutoff else None
        if decision is not None:
            calls += 1
            seconds += track['seconds']
            if decision['species'] in names:
                label = decision['species']
                confidence = track['probabilities'][names.index(label)]
        votes.append((label, confidence))
    label, confidence = aggregate_votes(votes)
    empty = record['is_empty']
    return {'species': 'none' if empty else label, 'is_empty': empty, 'animal_count': record['animal_count'],
            'parse_error': False, 'confidence': 'high' if empty or (confidence or 0) >= confidence_threshold else
            ('low' if label else None), 'qwen_calls': calls, 'latency_seconds': seconds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('dev', 'test'), required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    params = settings()
    labels = vocabulary()
    cues = read_json(CONFIGS / 'p2_cues.json')
    ceiling = 1.01 if args.split == 'dev' else read_json(RESULTS / 'crop_fallback_dev_selection.json')['cutoff']
    signature = hashlib.sha256(repr((params['tuned'], params['detector_frames'], labels, cues, ceiling, 'letter-answer-v1')).encode()).hexdigest()
    path = RESULTS / f'crop_fallback_evidence_{args.split}.json'
    run = read_json(path) if path.exists() else None
    if run is None or run['signature'] != signature:
        run = {'signature': signature, 'ceiling': ceiling, 'clips': {}}
    rows = [row for row in select_rows(args.split, args.limit) if row['clip_id'] not in run['clips']]
    if not rows:
        return
    evidence = read_json(RESULTS / 'baseline_det_cache.json')
    classifier = Classifier(labels, [params['tuned']['template']])
    vlm = VLM('qwen')
    try:
        for index, row in enumerate(rows, 1):
            clip = row['clip_id']
            record = inspect_clip(row, evidence[clip], classifier, vlm, params, cues, ceiling)
            run['clips'][clip] = record
            write_json(path, run)
            calls = sum('qwen' in track for track in record['tracks'])
            print(f'{index}/{len(rows)} {clip} Qwen calls {calls}', flush=True)
    finally:
        vlm.close()


if __name__ == '__main__':
    main()
