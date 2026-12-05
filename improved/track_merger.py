"""Prune noisy short tracklets and merge fragmented tracks across brief occlusions."""
import math


def _centroid(box):
    return (0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]))


def merge_tracks(tracks, frame_size, min_frames=2, max_frame_gap=15, max_norm_dist=0.15):
    """Filter tracklets shorter than min_frames and stitch nearby end->start fragments."""
    if not tracks:
        return {}
    width, height = frame_size
    diag = math.hypot(max(1, width), max(1, height))
    valid = [sorted(obs, key=lambda item: item[0]) for obs in tracks.values() if len(obs) >= min_frames]
    if not valid:
        # Preserve the longest single observation if every track was length-1 (e.g., brief animal).
        longest = max(tracks.values(), key=len)
        return {0: sorted(longest, key=lambda item: item[0])}

    valid.sort(key=lambda obs: obs[0][0])
    merged = []
    for obs in valid:
        start_idx, start_box = obs[0]
        sx, sy = _centroid(start_box)
        best_pos = None
        best_dist = float('inf')
        for pos, existing in enumerate(merged):
            end_idx, end_box = existing[-1]
            gap = start_idx - end_idx
            if 0 < gap <= max_frame_gap:
                ex, ey = _centroid(end_box)
                norm_dist = math.hypot(sx - ex, sy - ey) / diag
                if norm_dist < max_norm_dist and norm_dist < best_dist:
                    best_dist = norm_dist
                    best_pos = pos
        if best_pos is not None:
            merged[best_pos].extend(obs)
            merged[best_pos].sort(key=lambda item: item[0])
        else:
            merged.append(list(obs))
    return {index: obs for index, obs in enumerate(merged)}
