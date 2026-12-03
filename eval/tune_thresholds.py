"""Select MVP settings using only the development split."""
import argparse
from itertools import product
from statistics import mean

from baseline.detector_tracker import DetectorCache
from baseline.frame_sampling import sample_frames
from config import CONFIGS, RESULTS, settings, write_json
from dataset import CLIPS, select_rows, vocabulary
from eval.metrics import measure
from improved.bioclip_classifier import Classifier, TEMPLATES
from improved.detector_stage import candidate_tracks
from improved.track_aggregation import aggregate_probabilities, ranked_crops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, help='Exercise the tuner without saving production settings')
    args = parser.parse_args()
    params = settings()
    dev = select_rows('dev', args.limit)
    if not dev:
        raise ValueError('Development split is empty')
    if args.limit is None and not any(row['is_empty'] for row in dev):
        raise ValueError('Development split has no empty clips for threshold tuning')
    cache = DetectorCache()
    samples = [(row, cache.get(row['clip_id'])) for row in dev]
    threshold_table = []
    for threshold in params['empty_threshold_candidates']:
        pairs = [(r, {'is_empty': not any(d[4] >= threshold for _, ds in c['frames'] for d in ds)})
                 for r, c in samples]
        metrics = measure(pairs)
        threshold_table.append(dict(threshold=threshold, empty_f1=metrics['empty_f1'],
                                    animal_rejection=metrics['animal_false_rejection_rate']))
    winner = max(threshold_table, key=lambda x: (x['empty_f1'] or 0, -x['animal_rejection'], -x['threshold']))
    threshold = winner['threshold']
    labels = vocabulary()
    classifier = Classifier(labels, TEMPLATES)
    grid = list(product(params['crop_padding_candidates'], params['crops_per_track_candidates'], TEMPLATES))
    correctness = {config: [] for config in grid}
    counts = {'tracks': [], 'max': []}
    for row, evidence in samples:
        tracks, maximum = candidate_tracks(evidence['frames'], threshold)
        counts['tracks'].append(abs(len(tracks) - row['animal_count']))
        counts['max'].append(abs(maximum - row['animal_count']))
        if row['is_empty']:
            continue
        if not tracks:
            for scores in correctness.values():
                scores.append((False, None))
            continue
        frames = dict(sample_frames(CLIPS / row['clip_id'], cache.count))
        for padding in params['crop_padding_candidates']:
            crops = ranked_crops(tracks, frames, padding, max(params['crops_per_track_candidates']))
            for template in TEMPLATES:
                vectors = [classifier.probabilities(images, template) for images in crops.values()]
                for k in params['crops_per_track_candidates']:
                    guess, probability = aggregate_probabilities(vectors, labels, k)
                    correctness[padding, k, template].append((guess == row['species'], probability))
        print(f"Tuned on {row['clip_id']}", flush=True)
    choices = [{'padding': p, 'crops_per_track': k, 'template': t,
                'accuracy': mean(ok for ok, _ in correctness[p, k, t]) if correctness[p, k, t] else 0}
               for p, k, t in grid]
    best = max(choices, key=lambda x: (x['accuracy'], -x['crops_per_track']))
    count_mae = {key: mean(errors) for key, errors in counts.items()}
    classified = correctness[best['padding'], best['crops_per_track'], best['template']]
    confidence_table = []
    for confidence in params['bioclip_confidence_candidates']:
        kept = [ok for ok, score in classified if score is not None and score >= confidence]
        confidence_table.append(dict(threshold=confidence, accuracy=mean(kept) if kept else 0,
                                     coverage=len(kept) / len(classified) if classified else 0))
    confidence_score = max(confidence_table,
                           key=lambda row: (row['accuracy'] >= params['bioclip_confidence_target'],
                                            row['coverage'] if row['accuracy'] >= params['bioclip_confidence_target']
                                            else row['accuracy'], row['coverage']))
    tuned = dict(empty_threshold=threshold, padding=best['padding'], crops_per_track=best['crops_per_track'],
                 template=best['template'], count_method=min(count_mae, key=count_mae.get),
                 confidence_threshold=confidence_score['threshold'])
    report = dict(dev_clips=len(dev), threshold_curve=threshold_table, classifier_grid=choices,
                  count_mae=count_mae, confidence_curve=confidence_table, selected=tuned)
    write_json(RESULTS / ('tuning_smoke.json' if args.limit is not None else 'tuning_dev.json'), report)
    if args.limit is None:
        import yaml

        path = CONFIGS / 'pipeline.yaml'
        temporary = path.with_suffix('.yaml.tmp')
        temporary.write_text(yaml.safe_dump({**params, 'tuned': tuned}, sort_keys=False))
        temporary.replace(path)
    print(tuned)


if __name__ == '__main__':
    main()
