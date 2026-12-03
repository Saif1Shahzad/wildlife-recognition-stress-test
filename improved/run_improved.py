"""Run the dev-tuned detector, crop, BioCLIP and tracking MVP."""
import argparse
import hashlib
from time import perf_counter

from baseline.detector_tracker import DetectorCache
from baseline.frame_sampling import sample_frames
from config import CONFIGS, RESULTS, read_json, settings, write_json
from dataset import CLIPS, select_rows, vocabulary
from improved.bioclip_classifier import Classifier
from improved.detector_stage import candidate_tracks
from improved.track_aggregation import classify_tracks, ranked_crops


def predict(clip, cached, classifier, params, detector_frames):
    start = perf_counter()
    tracks, maximum = candidate_tracks(cached['frames'], params['empty_threshold'])
    if maximum:
        frames = dict(sample_frames(CLIPS / clip, detector_frames))
        crops = ranked_crops(tracks, frames, params['padding'], params['crops_per_track'])
        species, probability = classify_tracks(classifier, crops, params['template'], params['crops_per_track'])
        confidence = None if probability is None else ('high' if probability >= params['confidence_threshold'] else 'low')
    else:
        species, probability, confidence = 'none', None, 'high'
    elapsed = perf_counter() - start
    return dict(species=species, is_empty=maximum == 0, species_probability=probability,
                confidence=confidence, parse_error=False, animal_count=maximum if params['count_method'] == 'max' else len(tracks),
                det_max_per_frame=maximum, track_count=len(tracks),
                latency_seconds=elapsed + cached['detection_latency_seconds'],
                stages={'detection': cached['detection_latency_seconds'], 'tracking_and_classification': elapsed})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('dev', 'test'), required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--classifier', choices=('bioclip', 'speciesnet'), default='bioclip')
    parser.add_argument('--use-vlm-fallback', action='store_true',
                        help='Use the development-selected Qwen crop tie-breaker')
    args = parser.parse_args()
    configuration = settings()
    params = configuration.get('tuned')
    if params is None:
        raise ValueError('Run eval.tune_thresholds on the development split before improved evaluation')
    labels = vocabulary()
    use_speciesnet = args.classifier == 'speciesnet'
    if use_speciesnet and args.use_vlm_fallback:
        parser.error('The VLM fallback cutoff is calibrated for BioCLIP. Evaluate SpeciesNet on its own first.')
    if use_speciesnet:
        params = {**params, 'padding': 0.0}
    fallback = None
    if args.use_vlm_fallback:
        selection = read_json(RESULTS / 'crop_fallback_dev_selection.json')
        fallback = {'cutoff': selection['cutoff'], 'cues': read_json(CONFIGS / 'p2_cues.json')}
    identity = (params, labels, fallback) if fallback is not None else (params, labels)
    signature = hashlib.sha256(repr(identity).encode()).hexdigest()
    output_name = 'improved_speciesnet.json' if use_speciesnet else (
        'improved_with_fallback.json' if fallback is not None else 'improved.json')
    output = RESULTS / output_name
    run = read_json(output) if output.is_file() else None
    if run is None or run['signature'] != signature:
        run = {'signature': signature, 'parameters': params, 'predictions': {}}
    pending = [row for row in select_rows(args.split, args.limit) if row['clip_id'] not in run['predictions']]
    if not pending:
        return
    if use_speciesnet:
        from improved.speciesnet_classifier import SpeciesNet

        classifier = SpeciesNet(labels)
        run['taxonomy_coverage'] = {label: len(matches) for label, matches in classifier.mapping.items()}
        run['device'] = classifier.model.device
        print(f'SpeciesNet loaded on {classifier.model.device}', flush=True)
    else:
        classifier = Classifier(labels, [params['template']])
    detector = DetectorCache()
    vlm = None
    if fallback is not None:
        from improved.vlm_fallback import inspect_clip, predict_from_evidence
        from models import VLM

        if fallback['cutoff'] > 0:
            vlm = VLM('qwen')
    try:
        for row in pending:
            clip = row['clip_id']
            evidence = detector.get(clip)
            if fallback is None:
                result = predict(clip, evidence, classifier, params, detector.count)
            else:
                record = inspect_clip(row, evidence, classifier, vlm, configuration, fallback['cues'],
                                      fallback['cutoff'])
                result = predict_from_evidence(record, fallback['cutoff'], params['confidence_threshold'])
            run['predictions'][clip] = result
            write_json(output, run)
            print(f"{clip}: {result['species']} ({result['latency_seconds']:.2f}s)", flush=True)
    finally:
        if vlm is not None:
            vlm.close()



if __name__ == '__main__':
    main()
