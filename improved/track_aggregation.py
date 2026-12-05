"""Crop ranked views of tracked animals and combine clip-level decisions."""
from collections import Counter


def ranked_crops(tracks, frames, padding, maximum, enhance_ir=False, ir_cfg=None):
    import cv2
    from PIL import Image

    crops = {}
    for track, observations in tracks.items():
        ranked = []
        for index, box in observations:
            frame = frames[index]
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = box
            dx, dy = (x2 - x1) * padding, (y2 - y1) * padding
            region = frame[max(0, int(y1 - dy)):min(h, round(y2 + dy)),
                           max(0, int(x1 - dx)):min(w, round(x2 + dx))]
            if min(region.shape[:2]) < 2:
                continue
            if enhance_ir:
                from improved.ir_enhance import maybe_enhance_crop

                cfg = ir_cfg or {}
                region, _ = maybe_enhance_crop(
                    region,
                    sat_threshold=cfg.get('sat_threshold', 15.0),
                    val_threshold=cfg.get('val_threshold', 55.0),
                    clip_limit=cfg.get('clip_limit', 2.5),
                    tile_grid=tuple(cfg.get('tile_grid', (8, 8))),
                )
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            ranked.append((sharpness, region))
        if ranked:
            ranked.sort(key=lambda item: item[0], reverse=True)
            crops[track] = [Image.fromarray(cv2.cvtColor(region, cv2.COLOR_BGR2RGB))
                            for _, region in ranked[:maximum]]
    return crops


def aggregate_probabilities(vectors, class_names, limit):
    votes = []
    for vector in vectors:
        probs = vector[:limit].mean(axis=0)
        best = int(probs.argmax())
        votes.append((class_names[best], float(probs[best])))
    return aggregate_votes(votes)


def aggregate_votes(votes):
    labels = [label for label, _ in votes]
    confidences = [confidence for _, confidence in votes]
    if not labels:
        return None, None
    majority = Counter(labels)
    scores = {label: sum(score for current, score in zip(labels, confidences) if current == label)
              for label in majority}
    label = max(majority, key=lambda name: (majority[name], scores[name], name))
    return label, scores[label] / majority[label]


def classify_tracks(classifier, crops, template, limit):
    vectors = (classifier.probabilities(images, template) for images in crops.values())
    return aggregate_probabilities(vectors, classifier.labels, limit)
