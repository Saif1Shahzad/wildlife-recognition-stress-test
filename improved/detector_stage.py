"""Convert cached detections to the improved system's candidate tracks."""
from baseline.detector_tracker import track_frames


def candidate_tracks(frames, threshold):
    tracks, maximum = track_frames(frames, threshold)
    if not tracks and maximum:
        # A single late detection may never become a confirmed ByteTrack ID.
        index, box = max(((index, box) for index, boxes in frames for box in boxes),
                         key=lambda pair: pair[1][4])
        tracks = {0: [(index, box[:4])]}
    return tracks, maximum
