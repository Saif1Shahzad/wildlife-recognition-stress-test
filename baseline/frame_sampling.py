"""Segment-center video sampling shared by the paper-style and detector baselines."""
from pathlib import Path


def sample_frames(video: Path, count: int):
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open video {video}')
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 1:
            raise ValueError(f'No frames reported for {video}')
        decoded = {}
        for i in range(count):
            index = ((2 * i + 1) * total) // (2 * count)
            if index not in decoded:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f'Could not decode frame {index} in {video}')
                decoded[index] = frame
            yield index, decoded[index]
    finally:
        capture.release()


def paper_images(video, count, long_side):
    import cv2
    from PIL import Image

    images = []
    for _, frame in sample_frames(video, count):
        h, w = frame.shape[:2]
        scale = long_side / max(h, w)
        resized = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        images.append(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)))
    return images
