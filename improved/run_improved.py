"""Run the dev-tuned detector, crop, specialist classifier, and tracking pipeline."""
import argparse
import hashlib
from time import perf_counter

from baseline.detector_tracker import DetectorCache, track_frames
from baseline.frame_sampling import sample_frames
from config import CONFIGS, RESULTS, read_json, settings, write_json
from dataset import CLIPS, select_rows, vocabulary
from improved.bioclip_classifier import Classifier
from improved.detector_stage import candidate_tracks
from improved.temporal_gate import has_temporal_support
from improved.track_aggregation import classify_tracks, ranked_crops
from improved.track_merger import merge_tracks


def predict(clip, cached, classifier, params, detector_frames, *,
            full_cfg=None, use_temporal_gate=False, use_sahi=False,
            use_ir_enhance=False, use_track_merge=False, detector_model=None,
            hybrid_router=None, aerial_classifier=None):
    import cv2
    from PIL import Image

    start = perf_counter()
    cfg = full_cfg or {}
    det_frames = cached['frames']
    det_latency = cached['detection_latency_seconds']

    if use_sahi and detector_model is not None:
        sahi_cfg = cfg.get('sahi', {})
        raw_frames = dict(sample_frames(CLIPS / clip, detector_frames))
        det_frames = []
        sahi_start = perf_counter()
        from improved.adaptive_sahi import detect_with_sahi
        for idx, frame in raw_frames.items():
            boxes = detect_with_sahi(
                frame, detector_model, params['empty_threshold'],
                trigger_conf=sahi_cfg.get('trigger_conf', 0.35),
                tile_size=sahi_cfg.get('tile_size', 512),
                overlap=sahi_cfg.get('overlap', 0.2),
            )
            det_frames.append([idx, boxes])
        det_latency += perf_counter() - sahi_start
    else:
        raw_frames = None

    gate_info = None
    if use_temporal_gate:
        tcfg = cfg.get('temporal_gate', {})
        supported, det_frames, gate_info = has_temporal_support(
            det_frames,
            gate_conf=tcfg.get('gate_conf', params['empty_threshold']),
            high_conf=tcfg.get('high_conf', 0.65),
            min_hits=tcfg.get('min_hits', 2),
            suppress_static=tcfg.get('suppress_static', True),
            iou_threshold=tcfg.get('iou_threshold', 0.92),
        )
        if not supported:
            tracks, maximum = {}, 0
        else:
            tracks, maximum = candidate_tracks(det_frames, params['empty_threshold'])
    else:
        tracks, maximum = candidate_tracks(det_frames, params['empty_threshold'])

    routed_to = None
    if maximum:
        frames = raw_frames if raw_frames is not None else dict(sample_frames(CLIPS / clip, detector_frames))
        first_frame = next(iter(frames.values()))
        h, w = first_frame.shape[:2]
        if use_track_merge and tracks:
            mcfg = cfg.get('track_merge', {})
            tracks = merge_tracks(
                tracks, (w, h),
                min_frames=mcfg.get('min_frames', 2),
                max_frame_gap=mcfg.get('max_frame_gap', 15),
                max_norm_dist=mcfg.get('max_norm_dist', 0.15),
            )
            # Recompute max simultaneous detections from filtered frames
            _, maximum = track_frames(det_frames, params['empty_threshold'])
            if not maximum and tracks:
                maximum = 1

        active_classifier = classifier
        active_padding = params['padding']
        if hybrid_router is not None and aerial_classifier is not None:
            mid_idx = sorted(frames)[len(frames) // 2]
            mid_rgb = Image.fromarray(cv2.cvtColor(frames[mid_idx], cv2.COLOR_BGR2RGB))
            thresh = cfg.get('viewpoint_router', {}).get('aerial_threshold', 0.55)
            if hybrid_router.is_aerial([mid_rgb], threshold=thresh):
                active_classifier = aerial_classifier
                active_padding = 0.4
                routed_to = 'bioclip_aerial'
            else:
                routed_to = 'speciesnet_trap'

        crops = ranked_crops(
            tracks, frames, active_padding, params['crops_per_track'],
            enhance_ir=use_ir_enhance, ir_cfg=cfg.get('ir_enhance'),
        )
        species, probability = classify_tracks(active_classifier, crops, params['template'], params['crops_per_track'])
        confidence = None if probability is None else ('high' if probability >= params['confidence_threshold'] else 'low')
    else:
        species, probability, confidence = 'none', None, 'high'
    elapsed = perf_counter() - start
    out = dict(
        species=species, is_empty=maximum == 0, species_probability=probability,
        confidence=confidence, parse_error=False,
        animal_count=maximum if params['count_method'] == 'max' else len(tracks),
        det_max_per_frame=maximum, track_count=len(tracks),
        latency_seconds=elapsed + det_latency,
        stages={'detection': det_latency, 'tracking_and_classification': elapsed},
    )
    if gate_info is not None:
        out['temporal_gate'] = gate_info
    if routed_to is not None:
        out['routed_classifier'] = routed_to
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('dev', 'test'), required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--classifier', choices=('bioclip', 'speciesnet', 'hybrid'), default='bioclip')
    parser.add_argument('--use-vlm-fallback', action='store_true',
                        help='Use the development-selected Qwen crop tie-breaker')
    parser.add_argument('--use-temporal-gate', action='store_true',
                        help='Require multi-frame support and suppress static background detections')
    parser.add_argument('--use-sahi', action='store_true',
                        help='Trigger 512x512 tiled MegaDetector when full-frame detections are weak or empty')
    parser.add_argument('--use-ir-enhance', action='store_true',
                        help='Apply luminance CLAHE to detected night/IR or low-light crops')
    parser.add_argument('--use-track-merge', action='store_true',
                        help='Prune 1-frame noise tracklets and merge occluded track fragments')
    parser.add_argument('--output', type=str, help='Optional custom filename inside results/')
    args = parser.parse_args()
    configuration = settings()
    params = configuration.get('tuned')
    if params is None:
        raise ValueError('Run eval.tune_thresholds on the development split before improved evaluation')
    labels = vocabulary()
    use_speciesnet = args.classifier == 'speciesnet'
    use_hybrid = args.classifier == 'hybrid'
    if (use_speciesnet or use_hybrid) and args.use_vlm_fallback:
        parser.error('The VLM fallback cutoff is calibrated for BioCLIP. Evaluate SpeciesNet/Hybrid on its own first.')
    if use_speciesnet or use_hybrid:
        params = {**params, 'padding': 0.0}
    fallback = None
    if args.use_vlm_fallback:
        selection = read_json(RESULTS / 'crop_fallback_dev_selection.json')
        fallback = {'cutoff': selection['cutoff'], 'cues': read_json(CONFIGS / 'p2_cues.json')}
    flags = (args.classifier, args.use_temporal_gate, args.use_sahi, args.use_ir_enhance, args.use_track_merge)
    identity = (params, labels, fallback, flags)
    signature = hashlib.sha256(repr(identity).encode()).hexdigest()
    default_name = (
        'improved_hybrid.json' if use_hybrid else
        'improved_speciesnet.json' if use_speciesnet else
        'improved_with_fallback.json' if fallback is not None else
        'improved.json'
    )
    output = RESULTS / (args.output or default_name)
    run = read_json(output) if output.is_file() else None
    if run is None or run['signature'] != signature:
        run = {'signature': signature, 'parameters': params, 'flags': flags, 'predictions': {}}
    pending = [row for row in select_rows(args.split, args.limit) if row['clip_id'] not in run['predictions']]
    if not pending:
        return

    aerial_classifier = None
    hybrid_router = None
    if use_speciesnet or use_hybrid:
        from improved.speciesnet_classifier import SpeciesNet

        classifier = SpeciesNet(labels)
        run['taxonomy_coverage'] = {label: len(matches) for label, matches in classifier.mapping.items()}
        run['device'] = classifier.model.device
        print(f'SpeciesNet loaded on {classifier.model.device}', flush=True)
        if use_hybrid:
            from improved.viewpoint_router import ViewpointRouter

            aerial_classifier = Classifier(labels, [params['template']])
            hybrid_router = ViewpointRouter(aerial_classifier.model)
    else:
        classifier = Classifier(labels, [params['template']])

    detector = DetectorCache()
    detector_model = None
    if args.use_sahi:
        from models import Detector

        detector_model = Detector()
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
                result = predict(
                    clip, evidence, classifier, params, detector.count,
                    full_cfg=configuration,
                    use_temporal_gate=args.use_temporal_gate,
                    use_sahi=args.use_sahi,
                    use_ir_enhance=args.use_ir_enhance,
                    use_track_merge=args.use_track_merge,
                    detector_model=detector_model,
                    hybrid_router=hybrid_router,
                    aerial_classifier=aerial_classifier,
                )
            else:
                record = inspect_clip(row, evidence, classifier, vlm, configuration, fallback['cues'],
                                      fallback['cutoff'], router=hybrid_router)
                result = predict_from_evidence(record, fallback['cutoff'], params['confidence_threshold'])
            run['predictions'][clip] = result
            write_json(output, run)
            print(f"{clip}: {result['species']} ({result['latency_seconds']:.2f}s)", flush=True)
    finally:
        if vlm is not None:
            vlm.close()


if __name__ == '__main__':
    main()
