"""Validate local media and sample bounded frames from its original time line."""
from pathlib import Path

VIDEO_TYPES = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}
IMAGE_TYPES = {'.jpg', '.jpeg', '.png'}
MEDIA_TYPES = VIDEO_TYPES | IMAGE_TYPES


class Media:
    def __init__(self, path, max_duration=60, max_width=1920):
        import cv2

        self.path = Path(path)
        self.max_width = max_width
        self.image = self.path.suffix.lower() in IMAGE_TYPES
        self.cache = {}
        self.warnings = []
        if not self.path.is_file() or self.path.suffix.lower() not in MEDIA_TYPES:
            raise ValueError('Choose a readable MP4, MOV, AVI, MKV, WEBM, JPEG, or PNG file.')
        if self.image:
            frame = cv2.imread(str(self.path))
            if frame is None:
                raise ValueError('This image could not be decoded.')
            self.count, self.fps = 1, 1.0
            self.cache[0] = self._width(frame)
            self.warnings.append('Single image. Count uses the visible detections in this frame.')
            return
        capture = cv2.VideoCapture(str(self.path))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if not capture.isOpened() or not 0 < fps < 1000 or total < 1:
                raise ValueError('This video could not be decoded or has invalid frame metadata.')
            self.fps, self.count = fps, min(total, max(1, int(fps * max_duration)))
            if self.count < total:
                self.warnings.append(f'Analyzed the first {max_duration:g} seconds of this video.')
        finally:
            capture.release()

    def _width(self, frame):
        import cv2

        height, width = frame.shape[:2]
        if width > self.max_width:
            return cv2.resize(frame, (self.max_width, max(1, round(height * self.max_width / width))),
                              interpolation=cv2.INTER_AREA)
        return frame

    def sample(self, count):
        import cv2

        count = 1 if self.image else count
        indices = [((2 * i + 1) * self.count) // (2 * count) for i in range(count)]
        if any(i not in self.cache for i in indices):
            capture = cv2.VideoCapture(str(self.path))
            try:
                for i in sorted(set(indices) - self.cache.keys()):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, i)
                    ok, frame = capture.read()
                    if not ok:
                        raise ValueError(f'Video could not be decoded at frame {i}.')
                    self.cache[i] = self._width(frame)
            finally:
                capture.release()
        return [(i, self.cache[i]) for i in indices]


def rgb_image(frame, long_side=None):
    import cv2
    from PIL import Image

    if long_side:
        height, width = frame.shape[:2]
        scale = long_side / max(height, width)
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
