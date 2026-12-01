"""MegaDetector + ByteTrack baseline, with shared per-clip detector evidence."""
from time import perf_counter

from baseline.frame_sampling import sample_frames
from config import RESULTS, read_json, settings, write_json
from dataset import CLIPS


def track_frames(frames, threshold):
    import numpy as np
    import supervision as sv

    tracker = sv.ByteTrack(track_activation_threshold=threshold)
    tracks = {}
    maximum = 0
    for index, detections in frames:
        kept = [d for d in detections if d[4] >= threshold]
        maximum = max(maximum, len(kept))
        if kept:
            array = np.asarray(kept, dtype=np.float32)
            boxes = sv.Detections(xyxy=array[:, :4], confidence=array[:, 4],
                                  class_id=np.zeros(len(kept), dtype=int))
        else:
            boxes = sv.Detections.empty()
        tracked = tracker.update_with_detections(boxes)
        for box, track_id in zip(tracked.xyxy, tracked.tracker_id):
            tracks.setdefault(int(track_id), []).append((index, box.tolist()))
    return tracks, maximum


class DetectorCache:
    def __init__(self):
        self.path = RESULTS / 'baseline_det_cache.json'
        self.rows = read_json(self.path) if self.path.is_file() else {}
        params = settings()
        self.count = params['detector_frames']
        self.threshold = params['baseline_detector_confidence']
        self.minimum = min(self.threshold, *params['empty_threshold_candidates'])
        self.detector = None

    def get(self, clip_id):
        path = CLIPS / clip_id
        stat = path.stat()
        signature = [stat.st_size, stat.st_mtime_ns, self.count, self.minimum, self.threshold]
        cached = self.rows.get(clip_id)
        if cached is not None and cached['signature'] == signature:
            return cached
        from models import Detector

        if self.detector is None:
            self.detector = Detector()
        start = perf_counter()
        frames = []
        for index, frame in sample_frames(path, self.count):
            detections = self.detector.detect(frame, self.minimum)
            frames.append([index, [[*map(float, box), float(conf)]
                                   for box, conf in zip(detections.xyxy, detections.confidence)]])
        detection_time = perf_counter() - start
        start = perf_counter()
        tracks, maximum = track_frames(frames, self.threshold)
        row = {'signature': signature, 'frames': frames, 'det_track_count': len(tracks),
               'det_max_per_frame': maximum, 'det_is_empty': maximum == 0,
               'device': self.detector.device, 'detection_latency_seconds': detection_time,
               'tracking_latency_seconds': perf_counter() - start}
        self.rows[clip_id] = row
        write_json(self.path, self.rows)
        return row
