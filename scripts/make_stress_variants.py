"""Create deterministic low-light, blur, downscale, and occlusion variants."""
import hashlib
import random

from config import read_json, settings
from dataset import CLIPS, MANIFEST, add_rows


def main():
    import argparse
    import cv2
    import numpy as np

    argparse.ArgumentParser(description=__doc__).parse_args()

    seed = settings()['seed']
    rows = sorted((r for r in read_json(MANIFEST) if r['category'] == 'standard_day'),
                  key=lambda r: r['clip_id'])
    additions = []
    rng = random.Random(seed)
    for row in rng.sample(rows, min(30, len(rows))):
        parent = row['clip_id']
        names = {kind: f'{parent[:-4]}_{kind}.mp4' for kind in ('low_light', 'blur', 'downscale', 'occlusion')}
        capture = cv2.VideoCapture(str(CLIPS / parent))
        writers = {}
        try:
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f'Cannot read {parent}')
            h, w = frame.shape[:2]
            fps = capture.get(cv2.CAP_PROP_FPS) or 10
            for kind, name in names.items():
                if not (CLIPS / name).is_file():
                    temporary = CLIPS / f'.{name}'
                    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                    if not writer.isOpened():
                        raise RuntimeError(f'Cannot open writer for {name}')
                    writers[kind] = (writer, temporary)
            clip_seed = int.from_bytes(hashlib.sha256(f'{seed}:{parent}'.encode()).digest()[:8], 'big')
            noise = np.random.default_rng(clip_seed)
            x, y = noise.uniform(0.15, 0.65, 2)
            gamma = np.uint8(255 * (np.arange(256) / 255) ** 2.5)
            kernel = np.zeros((15, 15), dtype=np.float32)
            kernel[7, :] = 1 / 15
            while ok and writers:
                for kind, (writer, _) in writers.items():
                    if kind == 'low_light':
                        changed = np.uint8(np.clip(cv2.LUT(frame, gamma) + noise.normal(0, 5, frame.shape), 0, 255))
                    elif kind == 'blur':
                        changed = cv2.filter2D(frame, -1, kernel)
                    elif kind == 'downscale':
                        small = cv2.resize(frame, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
                        changed = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
                    else:
                        changed = frame.copy()
                        changed[int(h*y):int(h*(y+.22)), int(w*x):int(w*(x+.22))] = 0
                    writer.write(changed)
                ok, frame = capture.read()
        finally:
            capture.release()
            for writer, _ in writers.values():
                writer.release()
        for kind, name in names.items():
            if kind in writers:
                writers[kind][1].replace(CLIPS / name)
            additions.append({**row, 'clip_id': name, 'parent_clip': parent,
                              'category': 'stress', 'stress_type': kind})
    add_rows(additions)
    print(f'{len(additions)} variants indexed')


if __name__ == '__main__':
    main()
