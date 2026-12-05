"""Prepare a checked split and collect the development predictions needed for p2."""
import argparse
from datetime import datetime
import subprocess
import sys
import time

from config import DOCS, RESULTS, read_json
from dataset import CLIPS, MANIFEST, dataset_ready, select_rows


def run(*args):
    print(f'Running {" ".join(args)}', flush=True)
    subprocess.run([sys.executable, '-m', *args], check=True)


def validate_video_rows(rows):
    import cv2

    for row in rows:
        path = CLIPS / row['clip_id']
        capture = cv2.VideoCapture(str(path))
        ok, _ = capture.read()
        capture.release()
        if not ok:
            raise ValueError(f'Cannot decode {path}')


def worklog(message):
    timestamp = datetime.now().astimezone().isoformat(timespec='seconds')
    with (DOCS / 'WORKLOG.md').open('a') as handle:
        handle.write(f'\n- {timestamp} {message}\n')


def check_smoke(prompt):
    smoke_path = RESULTS / 'smoke' / f'baseline_qwen_{prompt}.json'
    path = smoke_path if smoke_path.is_file() else RESULTS / f'baseline_qwen_{prompt}.json'
    rows = read_json(path)['predictions']
    if len(rows) < 5 or all(row['parse_error'] for row in rows.values()):
        raise ValueError(f'{prompt} smoke check is incomplete or every response failed to parse')
    checked = list(rows.values())[:5]
    failures = sum(row['parse_error'] for row in checked)
    peak = max((row.get('peak_memory_gb') or 0 for row in checked), default=0)
    print(f'{prompt} smoke: {failures}/{len(checked)} parse errors, peak memory {peak:.2f} GB', flush=True)
    return sum(row['vlm_latency_seconds'] for row in checked) / len(checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-minutes', type=int, default=0)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait_minutes * 60
    rows = read_json(MANIFEST)
    while not dataset_ready(rows) and time.monotonic() < deadline:
        time.sleep(15)
        rows = read_json(MANIFEST)
    if not dataset_ready(rows):
        raise ValueError('Dataset is incomplete. Requires 20–25 aerial, 40–60 empty, and 120 stress clips.')
    validate_video_rows(rows)
    run('scripts.make_splits')
    run('scripts.make_species_names')
    dev_count = len(select_rows('dev'))
    worklog(f'Dataset readiness, video decoding, and grouped splits verified for {len(rows)} entries.')
    if args.prepare_only:
        return
    seconds = sum(check_smoke(prompt) for prompt in ('baseline', 'p1')) * dev_count
    print(f'Estimated Qwen baseline/p1 dev runtime: about {seconds / 60:.0f} minutes plus detector time.', flush=True)
    worklog(f'Started the Qwen baseline and p1 development runs on {dev_count} clips with resume enabled.')
    for prompt in ('baseline', 'p1'):
        run('baseline.run_baseline', '--model', 'qwen', '--prompt', prompt, '--split', 'dev')
        worklog(f'Completed the Qwen {prompt} development run.')
    run('eval.failure_analysis', '--model', 'qwen', '--split', 'dev', '--prompts', 'baseline', 'p1', '--visuals')
    worklog('Generated dev-only confusion evidence for p2 prompt design.')


if __name__ == '__main__':
    main()
