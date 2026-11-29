"""Select known-empty events from the public Caltech Camera Traps annotations."""
import argparse
from collections import defaultdict
import json
from random import Random
from urllib.request import urlopen
from zipfile import ZipFile

from config import settings
from dataset import ACQUISITION, CLIPS, add_rows

METADATA = 'https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_camera_traps.json.zip'
IMAGES = 'https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images/'


def fetch(url):
    with urlopen(url, timeout=25) as response:
        return response.read()


def main():
    import cv2
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=50)
    args = parser.parse_args()
    ACQUISITION.mkdir(exist_ok=True)
    archive = ACQUISITION / 'caltech.json.zip'
    if not archive.exists():
        archive.write_bytes(fetch(METADATA))
    with ZipFile(archive) as zfile:
        data = json.loads(zfile.read(next(name for name in zfile.namelist() if name.endswith('.json'))))
    empty_id = next(cat['id'] for cat in data['categories'] if cat['name'] == 'empty')
    labels = defaultdict(set)
    for ann in data['annotations']:
        labels[ann['image_id']].add(ann['category_id'])
    sequences = defaultdict(list)
    for image in data['images']:
        sequences[image.get('seq_id') or image['id']].append(image)
    events = [event for event in sequences.values() if all(labels[i['id']] == {empty_id} for i in event)]
    Random(settings()['seed']).shuffle(events)
    events.sort(key=lambda event: len(event) == 1)
    camera_use = defaultdict(int)
    additions = []
    for event in events:
        if len(additions) >= args.count:
            break
        camera = event[0]['location']
        if camera_use[camera] >= 3:
            continue
        seq = event[0].get('seq_id') or event[0]['id']
        name = f'caltech_{seq}.mp4'
        if not (CLIPS / name).exists():
            frames = []
            try:
                for image in sorted(event, key=lambda i: i.get('frame_num', 0))[:12]:
                    payload = fetch(IMAGES + image['file_name'])
                    frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        raise ValueError(f"Unreadable image {image['file_name']}")
                    frames.append(frame)
            except (OSError, ValueError) as error:
                print(f'Skipping event {seq}: {error}', flush=True)
                continue
            h, w = frames[0].shape[:2]
            scale = min(1, 768 / max(w, h))
            size = (int(w*scale)//2*2, int(h*scale)//2*2)
            temporary = CLIPS / f'.{name}'
            writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'mp4v'), 10, size)
            if not writer.isOpened():
                raise RuntimeError('Could not encode an empty event')
            for frame in frames:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                for _ in range(max(1, 20 // len(frames))):
                    writer.write(frame)
            writer.release()
            temporary.replace(CLIPS / name)
        additions.append(dict(clip_id=name, source='caltech', category='empty', is_empty=True,
                              species='none', animal_count=0, split_group=f'caltech_camera_{camera}',
                              event_frames=len(event)))
        camera_use[camera] += 1
    add_rows(additions)
    print(f'{len(additions)} empty events indexed')
    return int(len(additions) < args.count)


if __name__ == '__main__':
    raise SystemExit(main())
