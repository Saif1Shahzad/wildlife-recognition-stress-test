"""Label-free viewpoint routing (aerial drone vs. ground camera-trap) without oracle metadata."""


class ViewpointRouter:
    """Distinguish overhead aerial drone frames from ground-level camera traps."""

    PROMPTS = (
        'an aerial drone photograph of wildlife from above',
        'a ground-level wildlife camera-trap photograph',
    )

    def __init__(self, bioclip_model=None):
        self.model = bioclip_model
        self.text_features = (
            bioclip_model.text_features(list(self.PROMPTS)) if bioclip_model is not None else None
        )

    def aerial_probability(self, images):
        if self.model is not None and self.text_features is not None and images:
            probs = self.model.probabilities(images, self.text_features)
            return float(probs[:, 0].mean())
        return self._visual_heuristic(images)

    def is_aerial(self, images, threshold=0.55):
        return self.aerial_probability(images) >= threshold

    @staticmethod
    def _visual_heuristic(images):
        """Deterministic fallback scoring high-frequency uniform overhead terrain vs. timestamped traps."""
        import numpy as np

        if not images:
            return 0.0
        scores = []
        for img in images:
            arr = np.asarray(img.convert('RGB'), dtype=np.float32)
            h = arr.shape[0]
            top_var = float(arr[: max(1, h // 4)].var())
            bottom_var = float(arr[max(1, 3 * h // 4):].var())
            # Overhead terrain tends to have balanced top/bottom texture variance; ground traps have sky/canopy vs. floor.
            ratio = min(top_var, bottom_var) / (max(top_var, bottom_var) + 1e-6)
            scores.append(0.5 * ratio)
        return float(sum(scores) / len(scores))
