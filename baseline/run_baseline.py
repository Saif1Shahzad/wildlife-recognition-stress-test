"""Run a resumable Real-Wild-VLM-style recognition baseline."""
import argparse
import hashlib
from time import perf_counter

from baseline.detector_tracker import DetectorCache
from baseline.frame_sampling import paper_images
from baseline.parse_output import alias_map, parse_output
from baseline.prompts import build_prompt
from config import CONFIGS, RESULTS, VLM_REPOS, read_json, settings, write_json
from dataset import CLIPS, select_rows, vocabulary
from models import VLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=VLM_REPOS, default='qwen')
    parser.add_argument('--prompt', choices=('baseline', 'p1', 'p2'), default='baseline')
    parser.add_argument('--split', choices=('dev', 'test', 'all'), default='dev')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    params = settings()
    labels = vocabulary()
    cue_path = CONFIGS / 'p2_cues.json'
    cues = read_json(cue_path) if cue_path.is_file() else []
    if args.prompt == 'p2' and not cues:
        print('Using generic morphology cues. No dev-derived pair list has been saved.', flush=True)
    prompt = build_prompt(args.prompt, labels, cues)
    aliases = alias_map(labels)
    signature = hashlib.sha256(repr((prompt, aliases, params['vlm_frames'], params['vlm_long_side'],
                                    params['vlm_max_tokens'])).encode()).hexdigest()
    output = RESULTS / f'baseline_{args.model}_{args.prompt}.json'
    run = read_json(output) if output.is_file() else None
    if not run or run['signature'] != signature:
        run = {'signature': signature, 'model': args.model, 'prompt': args.prompt,
               'prompt_text': prompt, 'predictions': {}}
    predictions = run['predictions']
    remaining = [row for row in select_rows(args.split, args.limit) if row['clip_id'] not in predictions]
    if not remaining:
        print(f'Nothing to run. Output: {output}')
        return
    detector = DetectorCache()
    vlm = VLM(args.model)
    try:
        for index, row in enumerate(remaining, 1):
            clip = row['clip_id']
            det = detector.get(clip)
            start = perf_counter()
            images = paper_images(CLIPS / clip, params['vlm_frames'], params['vlm_long_side'])
            text, memory = vlm.predict(prompt, images)
            vlm_time = perf_counter() - start
            prediction = parse_output(text, aliases, args.prompt != 'baseline')
            prediction.update(raw_output=text, animal_count=det['det_track_count'],
                              det_is_empty=det['det_is_empty'], det_max_per_frame=det['det_max_per_frame'],
                              peak_memory_gb=memory, vlm_latency_seconds=vlm_time,
                              latency_seconds=vlm_time + det['detection_latency_seconds'] +
                              det['tracking_latency_seconds'])
            predictions[clip] = prediction
            write_json(output, run)
            print(f'{index}/{len(remaining)} {clip} {text!r} ({vlm_time:.2f}s VLM)', flush=True)
    finally:
        vlm.close()


if __name__ == '__main__':
    main()
