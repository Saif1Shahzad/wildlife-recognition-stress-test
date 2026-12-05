"""Adaptive SAHI tiled inference for missed small/camouflaged animals and dense aerial scenes."""


def generate_tiles(width, height, tile_size=512, overlap=0.2):
    """Generate (x1, y1, x2, y2) tile windows covering the frame with bounded overlap."""
    if width <= tile_size and height <= tile_size:
        return [(0, 0, width, height)]
    stride = max(1, int(round(tile_size * (1.0 - overlap))))

    def axis_starts(limit):
        if limit <= tile_size:
            return [0]
        starts = list(range(0, max(1, limit - tile_size + 1), stride))
        last = max(0, limit - tile_size)
        if starts[-1] != last:
            starts.append(last)
        return starts

    xs = axis_starts(width)
    ys = axis_starts(height)
    return [(x, y, min(width, x + tile_size), min(height, y + tile_size)) for y in ys for x in xs]


def nms_boxes(boxes, iou_threshold=0.5):
    """Pure-Python/NumPy class-agnostic NMS over [x1, y1, x2, y2, conf] detections."""
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: b[4], reverse=True)
    kept = []
    for box in ordered:
        ax1, ay1, ax2, ay2, _ = box
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        duplicate = False
        for ref in kept:
            rx1, ry1, rx2, ry2, _ = ref
            ix1, iy1 = max(ax1, rx1), max(ay1, ry1)
            ix2, iy2 = min(ax2, rx2), min(ay2, ry2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            area_b = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
            union = area_a + area_b - inter
            if union > 0.0 and (inter / union) >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(box)
    return kept


def detect_with_sahi(frame, detector, threshold, trigger_conf=0.35,
                     tile_size=512, overlap=0.2, force=False):
    """Run full-frame MegaDetector first; run tiled SAHI only when detections are weak/empty or forced."""
    base = detector.detect(frame, threshold)
    base_boxes = [[*map(float, box), float(conf)] for box, conf in zip(base.xyxy, base.confidence)]
    max_conf = max((b[4] for b in base_boxes), default=0.0)
    if not force and base_boxes and max_conf >= trigger_conf:
        return base_boxes
    h, w = frame.shape[:2]
    tiled = list(base_boxes)
    for x1, y1, x2, y2 in generate_tiles(w, h, tile_size=tile_size, overlap=overlap):
        patch = frame[y1:y2, x1:x2]
        res = detector.detect(patch, threshold)
        for box, conf in zip(res.xyxy, res.confidence):
            bx1, by1, bx2, by2 = map(float, box)
            tiled.append([bx1 + x1, by1 + y1, bx2 + x1, by2 + y1, float(conf)])
    return nms_boxes(tiled)
