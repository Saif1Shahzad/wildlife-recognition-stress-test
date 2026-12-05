"""Fetch a 100% public, ungated confirmatory benchmark (Caltech Camera Traps + KABR + stress)."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from random import Random
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

from config import CONFIGS, DATA, read_json, settings, write_json
from dataset import ACQUISITION, MANIFEST
from scripts.fetch_aerial_dataset import (
    REPO as KABR_REPO,
    SPECIES as KABR_SPECIES,
    fetch as fetch_kabr,
    filter_trimmed_annotations,
    materialize_video,
    read_csv,
    trim_frame_limit,
)
from scripts.fetch_empty_clips import IMAGES as CALTECH_IMAGES, METADATA as CALTECH_META, fetch as fetch_caltech

PUBLIC_CLIPS = DATA / 'public_clips'
PUBLIC_MANIFEST = DATA / 'public_confirmatory_manifest.json'
PUBLIC_NAMES = CONFIGS / 'public_species_names.json'

EXCLUDED_CALTECH = {'empty', 'car', 'person', 'human', 'vehicle', 'unknown', 'unidentifiable', 'other'}
CALTECH_SCIENTIFIC = {
    'bobcat': 'Lynx rufus',
    'coyote': 'Canis latrans',
    'deer': 'Odocoileus hemionus',
    'mule deer': 'Odocoileus hemionus',
    'raccoon': 'Procyon lotor',
    'opossum': 'Didelphis virginiana',
    'rabbit': 'Sylvilagus',
    'cottontail': 'Sylvilagus',
    'squirrel': 'Sciurus',
    'california ground squirrel': 'Otospermophilus beecheyi',
    'skunk': 'Mephitis mephitis',
    'striped skunk': 'Mephitis mephitis',
    'fox': 'Urocyon cinereoargenteus',
    'gray fox': 'Urocyon cinereoargenteus',
    'mountain lion': 'Puma concolor',
    'cougar': 'Puma concolor',
    'badger': 'Taxidea taxus',
    'black bear': 'Ursus americanus',
    'bear': 'Ursus americanus',
    'dog': 'Canis lupus familiaris',
    'cat': 'Felis catus',
    'cow': 'Bos taurus',
    'horse': 'Equus caballus',
    'pig': 'Sus scrofa',
    'bird': None,
    'rodent': None,
    'lizard': None,
    'snake': None,
    "grevy's zebra": 'Equus grevyi',
    'reticulated giraffe': 'Giraffa reticulata',
    'plains zebra': 'Equus quagga',
}


def _encode_burst(frames, target_path):
    import cv2

    h, w = frames[0].shape[:2]
    scale = min(1.0, 768 / max(w, h))
    size = (max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2))
    tmp = target_path.with_name('.' + target_path.name)
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*'mp4v'), 10, size)
    if not writer.isOpened():
        raise RuntimeError(f'Cannot encode {target_path.name}')
    try:
        for frame in frames:
            resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            for _ in range(max(1, 20 // len(frames))):
                writer.write(resized)
    finally:
        writer.release()
    tmp.replace(target_path)


def _download_caltech_events(existing_ids, seed, n_animals=40, n_empty=30):
    import cv2
    import numpy as np

    ACQUISITION.mkdir(parents=True, exist_ok=True)
    archive = ACQUISITION / 'caltech.json.zip'
    if not archive.exists():
        archive.write_bytes(fetch_caltech(CALTECH_META))
    with ZipFile(archive) as zf:
        data = json.loads(zf.read(next(n for n in zf.namelist() if n.endswith('.json'))))

    cat_names = {c['id']: c['name'].strip().lower().replace('_', ' ') for c in data['categories']}
    empty_id = next(cid for cid, cname in cat_names.items() if cname == 'empty')
    img_labels = defaultdict(set)
    for ann in data['annotations']:
        img_labels[ann['image_id']].add(ann['category_id'])

    sequences = defaultdict(list)
    for img in data['images']:
        sequences[img.get('seq_id') or img['id']].append(img)

    rng = Random(seed + 101)
    animal_candidates = defaultdict(list)
    empty_candidates = []
    for seq_id, imgs in sequences.items():
        if len(imgs) < 2:
            continue
        clip_name = f'caltech_{seq_id}.mp4'
        if clip_name in existing_ids:
            continue
        cats = {cat_names[cid] for img in imgs for cid in img_labels[img['id']] if cid in cat_names}
        if cats == {'empty'}:
            empty_candidates.append((seq_id, imgs))
        elif cats and not (cats & EXCLUDED_CALTECH) and len(cats) == 1:
            species = next(iter(cats))
            animal_candidates[species].append((seq_id, imgs, species))

    # Balance animal selection across species (up to 4 per species first, then fill)
    chosen_animals = []
    species_pools = list(animal_candidates.items())
    rng.shuffle(species_pools)
    for sp, pool in species_pools:
        rng.shuffle(pool)
    round_idx = 0
    while len(chosen_animals) < n_animals and round_idx < 8:
        for _, pool in species_pools:
            if round_idx < len(pool) and len(chosen_animals) < n_animals:
                chosen_animals.append(pool[round_idx])
        round_idx += 1

    rng.shuffle(empty_candidates)
    rows = []
    cam_counts = defaultdict(int)

    def _materialize_event(seq_id, imgs, category, is_empty, species, count):
        name = f'pub_caltech_{seq_id}.mp4'
        target = PUBLIC_CLIPS / name
        if not target.is_file():
            frames = []
            for img in sorted(imgs, key=lambda x: x.get('frame_num', 0))[:12]:
                payload = fetch_caltech(CALTECH_IMAGES + img['file_name'])
                frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError(f"Unreadable {img['file_name']}")
                frames.append(frame)
            _encode_burst(frames, target)
        return {
            'clip_id': name,
            'source': 'caltech_public',
            'category': category,
            'is_empty': is_empty,
            'species': species,
            'animal_count': count,
            'split_group': f"pub_cam_{imgs[0]['location']}",
            'event_frames': len(imgs),
        }

    animal_added = 0
    for seq_id, imgs, sp in chosen_animals:
        if animal_added >= n_animals:
            break
        cam = imgs[0]['location']
        if cam_counts[('animal', cam)] >= 3:
            continue
        try:
            row = _materialize_event(seq_id, imgs, 'public_trap', False, sp, 1)
            rows.append(row)
            cam_counts[('animal', cam)] += 1
            animal_added += 1
            print(f'Public Caltech animal {animal_added}/{n_animals}: {row["clip_id"]} ({sp})', flush=True)
        except (OSError, ValueError) as err:
            print(f'Skipping animal {seq_id}: {err}', flush=True)

    empty_added = 0
    used_animal_cams = {cam for (kind, cam) in cam_counts if kind == 'animal'}
    for seq_id, imgs in empty_candidates:
        if empty_added >= n_empty:
            break
        cam = imgs[0]['location']
        if cam in used_animal_cams or cam_counts[('empty', cam)] >= 3:
            continue
        try:
            row = _materialize_event(seq_id, imgs, 'empty', True, 'none', 0)
            rows.append(row)
            cam_counts[('empty', cam)] += 1
            empty_added += 1
            print(f'Public Caltech empty {empty_added}/{n_empty}: {row["clip_id"]}', flush=True)
        except (OSError, ValueError) as err:
            print(f'Skipping empty {seq_id}: {err}', flush=True)
    return rows


def _download_kabr_clips(existing_ids, seed, n_aerial=20):
    from shutil import copyfileobj

    ACQUISITION.mkdir(parents=True, exist_ok=True)
    catalog = ACQUISITION / 'kabr_clip_index.csv'
    if not catalog.exists():
        catalog.write_bytes(fetch_kabr('catalog/clip_index.csv'))
    candidates = [
        r for r in read_csv(catalog.read_bytes())
        if set(r['species_set'].split('|')) <= KABR_SPECIES.keys()
        and f"kabr_{r['clip_id']}.mp4" not in existing_ids
    ]
    Random(seed + 202).shuffle(candidates)
    rows = []
    for row in candidates:
        if len(rows) >= n_aerial:
            break
        clip = row['clip_id']
        name = f'pub_kabr_{clip}.mp4'
        try:
            label_path = ACQUISITION / f'{clip}.csv'
            if not label_path.exists():
                label_path.write_bytes(fetch_kabr(f'clips/{clip}/labels.csv'))
            target = PUBLIC_CLIPS / name
            original = ACQUISITION / f'kabr_{clip}.mp4'
            if not target.is_file():
                if not original.is_file():
                    tmp = original.with_suffix('.part')
                    with urlopen(KABR_REPO + f'clips/{clip}/clip.mp4', timeout=60) as src, tmp.open('wb') as dst:
                        copyfileobj(src, dst, length=1024 * 1024)
                    tmp.replace(original)
                materialize_video(original, target)
            max_frame = trim_frame_limit(original if original.is_file() else target)
            tracks = {}
            for ann in filter_trimmed_annotations(read_csv(label_path.read_bytes()), max_frame):
                if ann['outside'].strip().lower() in {'1', 'true', 'yes'} or not ann['track_id']:
                    continue
                if ann['species'] not in KABR_SPECIES:
                    raise ValueError(f"Unresolved {ann['species']}")
                sp = KABR_SPECIES[ann['species']]
                if tracks.setdefault(ann['track_id'], sp) != sp:
                    raise ValueError('Conflicting track species')
            counts = Counter(tracks.values()).most_common()
            if not counts or (len(counts) > 1 and counts[0][1] == counts[1][1]):
                raise ValueError('Tie in dominant species')
            rows.append({
                'clip_id': name,
                'source': 'kabr_public',
                'category': 'aerial',
                'is_empty': False,
                'species': counts[0][0],
                'animal_count': len(tracks),
                'split_group': row['fair2_video_eventID'] or row['video_id'],
            })
            print(f'Public KABR {len(rows)}/{n_aerial}: {name} ({counts[0][0]}, n={len(tracks)})', flush=True)
        except (KeyError, ValueError, URLError, OSError) as err:
            print(f'Skipping KABR {clip}: {err}', flush=True)
    return rows


def _make_public_stress(animal_rows, seed, n_parents=15):
    import cv2
    import numpy as np

    rng = Random(seed + 303)
    sampled = rng.sample(sorted(animal_rows, key=lambda r: r['clip_id']), min(n_parents, len(animal_rows)))
    additions = []
    for row in sampled:
        parent = row['clip_id']
        names = {k: f'{parent[:-4]}_{k}.mp4' for k in ('low_light', 'blur', 'downscale', 'occlusion')}
        cap = cv2.VideoCapture(str(PUBLIC_CLIPS / parent))
        writers = {}
        try:
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            fps = cap.get(cv2.CAP_PROP_FPS) or 10
            for kind, name in names.items():
                if not (PUBLIC_CLIPS / name).is_file():
                    tmp = PUBLIC_CLIPS / f'.{name}'
                    wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                    writers[kind] = (wr, tmp)
            cseed = int.from_bytes(hashlib.sha256(f'{seed}:{parent}'.encode()).digest()[:8], 'big')
            noise = np.random.default_rng(cseed)
            x, y = noise.uniform(0.15, 0.65, 2)
            gamma = np.uint8(255 * (np.arange(256) / 255) ** 2.5)
            kernel = np.zeros((15, 15), dtype=np.float32)
            kernel[7, :] = 1 / 15
            while ok and writers:
                for kind, (wr, _) in writers.items():
                    if kind == 'low_light':
                        ch = np.uint8(np.clip(cv2.LUT(frame, gamma) + noise.normal(0, 5, frame.shape), 0, 255))
                    elif kind == 'blur':
                        ch = cv2.filter2D(frame, -1, kernel)
                    elif kind == 'downscale':
                        sm = cv2.resize(frame, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
                        ch = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
                    else:
                        ch = frame.copy()
                        ch[int(h * y):int(h * (y + 0.22)), int(w * x):int(w * (x + 0.22))] = 0
                    wr.write(ch)
                ok, frame = cap.read()
        finally:
            cap.release()
            for wr, _ in writers.values():
                wr.release()
        for kind, name in names.items():
            if kind in writers:
                writers[kind][1].replace(PUBLIC_CLIPS / name)
            additions.append({**row, 'clip_id': name, 'parent_clip': parent,
                              'category': 'stress', 'stress_type': kind})
    return additions


def _write_public_species_names(rows):
    labels = sorted({r['species'] for r in rows if not r['is_empty']})
    entries = {}
    for label in labels:
        sci = CALTECH_SCIENTIFIC.get(label)
        entries[label] = {
            'common': label,
            'scientific': sci,
            'synonyms': [sci] if sci else [],
        }
    write_json(PUBLIC_NAMES, entries)
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--animals', type=int, default=40)
    parser.add_argument('--empty', type=int, default=30)
    parser.add_argument('--aerial', type=int, default=20)
    parser.add_argument('--stress-parents', type=int, default=15)
    args = parser.parse_args()

    PUBLIC_CLIPS.mkdir(parents=True, exist_ok=True)
    seed = settings()['seed']
    existing = {r['clip_id'] for r in read_json(MANIFEST)} if MANIFEST.is_file() else set()
    caltech_rows = _download_caltech_events(existing, seed, n_animals=args.animals, n_empty=args.empty)
    kabr_rows = _download_kabr_clips(existing, seed, n_aerial=args.aerial)
    animal_parents = [r for r in caltech_rows if not r['is_empty']]
    stress_rows = _make_public_stress(animal_parents, seed, n_parents=args.stress_parents)
    all_rows = caltech_rows + kabr_rows + stress_rows
    write_json(PUBLIC_MANIFEST, all_rows)
    names = _write_public_species_names(all_rows)
    print(f'Wrote {len(all_rows)} public confirmatory clips across {len(names)} species -> {PUBLIC_MANIFEST}')


if __name__ == '__main__':
    main()
