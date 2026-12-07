"""Shared local detection evidence, including the detector's person class."""
from time import perf_counter


def scan(media, manager, config, progress, sahi=False):
    import cv2

    started = perf_counter()
    detector = manager.get_detector()
    initial_device = detector.device
    target_fps = config['app']['detector_fps']
    count = min(media.count, max(1, round(media.count * target_fps / media.fps)))
    progress(0.08, 'Sampling frames')
    sampled = media.sample(count)
    frames = dict(sampled)
    evidence = []
    people = set()
    sahi_used = False
    night = []
    for number, (index, frame) in enumerate(sampled):
        progress(0.15 + 0.36 * number / len(sampled), 'Detecting animals and people')
        raw = detector.detect_all(frame, min(0.1, config['app']['person_threshold']))
        boxes = []
        for box, score, label in zip(raw.xyxy, raw.confidence, raw.class_id):
            if label == 0:
                boxes.append([*map(float, box), float(score)])
            if label == 1 and score >= config['app']['person_threshold']:
                people.add(index)
        if sahi and max((box[4] for box in boxes), default=0) < config['app']['sahi_threshold']:
            sliced, person, used = sliced_detections(detector, frame, config['app']['person_threshold'])
            if used:
                boxes = merge_boxes(boxes + sliced)
                sahi_used = True
            if person:
                people.add(index)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturation, value = hsv[:, :, 1].mean(), hsv[:, :, 2].mean()
        night.append(saturation < 15 or value < 55)
        evidence.append((index, boxes))
    warnings = []
    if people:
        warnings.append('A sampled frame triggered person detection.')
    if initial_device != detector.device:
        warnings.append('Detection switched from MPS to CPU and may take longer.')
    return {'frames': frames, 'detections': evidence, 'people': people, 'night': sum(night) > len(night) / 2,
            'sahi': sahi_used, 'elapsed': perf_counter() - started, 'warnings': warnings}


def sliced_detections(detector, frame, person_threshold):
    height, width = frame.shape[:2]
    size, stride = 512, 410
    if max(height, width) <= size:
        return [], False, False
    ys = list(range(0, max(height - size, 0), stride)) + [max(0, height - size)]
    xs = list(range(0, max(width - size, 0), stride)) + [max(0, width - size)]
    boxes = []
    people = False
    for y in ys:
        for x in xs:
            result = detector.detect_all(frame[y:y + size, x:x + size], min(0.1, person_threshold))
            for box, score, label in zip(result.xyxy, result.confidence, result.class_id):
                if label == 0:
                    x1, y1, x2, y2 = map(float, box)
                    boxes.append([x1 + x, y1 + y, x2 + x, y2 + y, float(score)])
                if label == 1 and score >= person_threshold:
                    people = True
    return boxes, people, True


def merge_boxes(boxes):
    import cv2

    if not boxes:
        return []
    xywh = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2, _ in boxes]
    keep = cv2.dnn.NMSBoxes(xywh, [box[4] for box in boxes], 0.099, 0.5)
    return [boxes[int(i)] for i in keep]


def flags(detection):
    return {'night_ir': bool(detection['night']), 'sahi_triggered': bool(detection['sahi']),
            'vlm_fallback_used': False, 'person_detected': bool(detection['people']), 'parse_error': False}


def track_boxes(observations, frames):
    boxes = []
    for index, (x1, y1, x2, y2) in observations:
        h, w = frames[index].shape[:2]
        coordinates = [max(0.0, min(1.0, float(v))) for v in (x1 / w, y1 / h, x2 / w, y2 / h)]
        boxes.append({'frame': int(index), 'xyxy': coordinates})
    return boxes
