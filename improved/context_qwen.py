"""Separate the empty gate from Qwen recognition using crops and a context view."""
import argparse
import hashlib
from time import perf_counter

from baseline.frame_sampling import sample_frames
from baseline.parse_output import alias_map, parse_output
from config import CONFIGS, RESULTS, read_json, settings, write_json
from dataset import CLIPS, select_rows, vocabulary
from eval.evaluate import evaluate, load_predictions
from improved.detector_stage import candidate_tracks
from improved.track_aggregation import ranked_crops
from models import VLM


def view_prompt(labels, cues, aerial):
    viewpoint = ('Use the outline, proportions and dorsal patterns visible from above.' if aerial else
                 'Use muzzle, silhouette, feet and tail shape for a camera-trap view.')
    return '\n'.join(['Identify the primary animal. The first image is the scene and the others are crops of that animal.',
                      viewpoint, 'Check consistency across images. In infrared, ignore color.',
                      *cues, 'Choose exactly one of these labels:', ', '.join(labels),
                      'Return one line. Write the chosen species name, then a pipe character, then High or Low.'])


def predict(row, detector, params, model, prompts, aliases, router=None):
    import cv2
    from PIL import Image
    from improved.viewpoint_router import ViewpointRouter

    started = perf_counter()
    common = params['tuned']
    tracks, count = candidate_tracks(detector['frames'], common['empty_threshold'])
    inference = 0.0
    if count:
        frames = dict(sample_frames(CLIPS / row['clip_id'], params['detector_frames']))
        dominant = max(tracks, key=lambda key: len(tracks[key]))
        observations = tracks[dominant]
        context_index = observations[len(observations) // 2][0]
        wide = Image.fromarray(cv2.cvtColor(frames[context_index], cv2.COLOR_BGR2RGB))
        wide.thumbnail((512, 512))
        active_router = router or ViewpointRouter()
        aerial = active_router.is_aerial([wide], params.get('viewpoint_router', {}).get('aerial_threshold', 0.55))
        crops = ranked_crops({dominant: observations}, frames, common['padding'], 2).get(dominant, [])
        for crop in crops:
            crop.thumbnail((384, 384))
        model_started = perf_counter()
        text, _ = model.predict(prompts[aerial], [wide, *crops])
        inference = perf_counter() - model_started
        prediction = parse_output(text, aliases, allow_empty=False)
        prediction.update(raw_output=text, is_empty=False, aerial_routed=aerial)
    else:
        prediction = {'species': 'none', 'is_empty': True, 'confidence': 'high', 'parse_error': False}
    prediction.update(animal_count=count if common['count_method'] == 'max' else len(tracks),
                      latency_seconds=perf_counter() - started + detector['detection_latency_seconds'],
                      vlm_latency_seconds=inference)
    return prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('dev', 'test'), required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    params = settings()
    labels = vocabulary()
    cues = read_json(CONFIGS / 'p2_cues.json')
    prompts = {aerial: view_prompt(labels, cues, aerial) for aerial in (False, True)}
    signature = hashlib.sha256(repr((params, prompts)).encode()).hexdigest()
    path = RESULTS / f'context_qwen_{args.split}.json'
    run = read_json(path) if path.exists() else None
    if run is None or run['signature'] != signature:
        run = {'signature': signature, 'predictions': {}}
    rows = select_rows(args.split, args.limit)
    pending = [r for r in rows if r['clip_id'] not in run['predictions']]
    if pending:
        raw = read_json(RESULTS / 'baseline_det_cache.json')
        aliases = alias_map(labels)
        vlm = VLM('qwen')
        try:
            for number, row in enumerate(pending, 1):
                clip = row['clip_id']
                result = predict(row, raw[clip], params, vlm, prompts, aliases)
                run['predictions'][clip] = result
                write_json(path, run)
                print(f"{number}/{len(pending)} {clip} {result['species']!r}", flush=True)
        finally:
            vlm.close()
    if args.limit is None:
        reference = load_predictions(RESULTS / 'baseline_qwen_baseline.json')
        report = evaluate(rows, run['predictions'], reference)
        write_json(RESULTS / f'context_qwen_eval_{args.split}.json', report)
        print(f"{args.split} context Qwen accuracy: {report['overall']['accuracy']:.1%}", flush=True)


if __name__ == '__main__':
    main()
