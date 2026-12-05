"""Use KABR-derived clips with visible-track annotations aligned to the cut."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import io
from shutil import copyfileobj
from random import Random
from urllib.error import URLError
from urllib.request import urlopen

from config import settings
from dataset import ACQUISITION, CLIPS, add_rows

REPO = 'https://huggingface.co/datasets/imageomics/drone-maneuver-clips/resolve/main/'
SPECIES = {'Giraffe': 'reticulated giraffe', 'Grevys Zebra': "grevy's zebra", 'Plains Zebra': 'plains zebra'}


def fetch(name):
    with urlopen(REPO + name, timeout=45) as response:
        return response.read()


def read_csv(payload):
    return list(csv.DictReader(io.StringIO(payload.decode('utf-8-sig'))))


def materialize_video(source, target):
    import cv2

    capture = cv2.VideoCapture(str(source))
    writer = None
    temporary = target.with_name('.' + target.name)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps:
            raise ValueError(f'Cannot read video {source.name}')
        for _ in range(round(15 * fps)):
            ok, frame = capture.read()
            if not ok:
                break
            if writer is None:
                h, w = frame.shape[:2]
                ratio = min(1, 1080 / w)
                size = (int(w * ratio) // 2 * 2, int(h * ratio) // 2 * 2)
                writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
                if not writer.isOpened():
                    raise ValueError(f'Cannot write {target.name}')
            writer.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
        if writer is None:
            raise ValueError(f'No decoded frames in {source.name}')
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    temporary.replace(target)


def trim_frame_limit(source):
    import cv2

    capture = cv2.VideoCapture(str(source))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        return round(15 * fps) if fps else None
    finally:
        capture.release()


def filter_trimmed_annotations(annotations, max_frame):
    """Retain annotations visible inside the 15-second trimmed clip window."""
    if max_frame is None:
        return annotations
    kept = []
    for ann in annotations:
        frame_val = ann.get('frame') or ann.get('frame_id') or ann.get('frame_idx')
        if frame_val is not None and str(frame_val).strip() != '':
            try:
                if int(float(frame_val)) >= max_frame:
                    continue
            except ValueError:
                pass
        kept.append(ann)
    return kept


def index_clip(row):
    clip = row['clip_id']
    name = f'kabr_{clip}.mp4'
    try:
        label_path = ACQUISITION / f'{clip}.csv'
        if not label_path.exists():
            label_path.write_bytes(fetch(f'clips/{clip}/labels.csv'))
        max_frame = None
        if not (CLIPS / name).is_file():
            original = ACQUISITION / name
            if not original.is_file():
                temporary = original.with_suffix('.part')
                with urlopen(REPO + f'clips/{clip}/clip.mp4', timeout=60) as source, temporary.open('wb') as target:
                    copyfileobj(source, target, length=1024 * 1024)
                temporary.replace(original)
            max_frame = trim_frame_limit(original)
            materialize_video(original, CLIPS / name)
        elif (ACQUISITION / name).is_file():
            max_frame = trim_frame_limit(ACQUISITION / name)
        tracks = {}
        for ann in filter_trimmed_annotations(read_csv(label_path.read_bytes()), max_frame):
            if ann['outside'].strip().lower() in {'1', 'true', 'yes'} or not ann['track_id']:
                continue
            if ann['species'] not in SPECIES:
                raise ValueError(f"Unresolved KABR label {ann['species']!r}")
            species = SPECIES[ann['species']]
            if tracks.setdefault(ann['track_id'], species) != species:
                raise ValueError(f"Conflicting label for track {ann['track_id']}")
        counts = Counter(tracks.values()).most_common()
        if not counts or (len(counts) > 1 and counts[0][1] == counts[1][1]):
            raise ValueError('No unique dominant species from annotated tracks')
        return dict(clip_id=name, source='kabr', category='aerial', is_empty=False,
                    species=counts[0][0], animal_count=len(tracks),
                    split_group=row['fair2_video_eventID'] or row['video_id'])
    except (KeyError, ValueError, URLError, OSError) as error:
        return str(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=22)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    ACQUISITION.mkdir(exist_ok=True)
    catalog = ACQUISITION / 'kabr_clip_index.csv'
    if not catalog.exists():
        catalog.write_bytes(fetch('catalog/clip_index.csv'))
    candidates = [r for r in read_csv(catalog.read_bytes()) if set(r['species_set'].split('|')) <= SPECIES.keys()]
    Random(settings()['seed']).shuffle(candidates)
    skipped = []
    additions = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for row, outcome in zip(candidates, executor.map(index_clip, candidates)):
            if isinstance(outcome, str):
                skipped.append((row['clip_id'], outcome))
                print(f"Skipping {row['clip_id']}: {outcome}", flush=True)
            elif len(additions) < args.count:
                additions.append(outcome)
                print(f"Indexed {outcome['clip_id']} ({len(additions)}/{args.count})", flush=True)
    add_rows(additions)
    if len(additions) < args.count:
        with (ACQUISITION.parent / 'aerial_labels_todo.csv').open('w') as handle:
            writer = csv.writer(handle)
            writer.writerow(['source_clip', 'reason', 'species', 'animal_count'])
            writer.writerows((clip, reason, '', '') for clip, reason in skipped)
    print(f'{len(additions)} aerial clips indexed')
    return int(len(additions) < args.count)


if __name__ == '__main__':
    raise SystemExit(main())
