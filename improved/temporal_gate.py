"""Temporal empty rejection and static-box background false-positive suppression."""


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def suppress_static_boxes(frames, iou_threshold=0.92, min_static_frames=3, high_conf_exempt=0.50):
    """Filter persistent zero-motion detections (rocks, logs, shadows) while preserving high-confidence animals."""
    all_boxes = [(idx, box) for idx, boxes in frames for box in boxes]
    if len(all_boxes) < min_static_frames:
        return frames
    kept_frames = []
    for idx, boxes in frames:
        kept = []
        for box in boxes:
            if box[4] >= high_conf_exempt:
                kept.append(box)
                continue
            matches = sum(
                1 for other_idx, other in all_boxes
                if other_idx != idx and box_iou(box[:4], other[:4]) >= iou_threshold
            )
            if matches + 1 >= min_static_frames:
                continue
            kept.append(box)
        kept_frames.append([idx, kept])
    return kept_frames


def has_temporal_support(frames, gate_conf=0.40, high_conf=0.65, min_hits=2,
                         suppress_static=True, iou_threshold=0.92, high_conf_exempt=0.50):
    """Decide whether a clip contains genuine animal motion/presence rather than sporadic background noise."""
    filtered = suppress_static_boxes(
        frames, iou_threshold=iou_threshold, high_conf_exempt=high_conf_exempt
    ) if suppress_static else frames
    per_frame_max = [max((box[4] for box in boxes), default=0.0) for _, boxes in filtered]
    peak = max(per_frame_max, default=0.0)
    hits = sum(score >= gate_conf for score in per_frame_max)
    supported = peak >= high_conf or hits >= min_hits
    return supported, filtered, {'peak_confidence': peak, 'supporting_frames': hits}
