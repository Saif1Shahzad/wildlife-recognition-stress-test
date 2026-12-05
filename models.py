"""Local detector, VLM and BioCLIP inference adapters."""
import gc

from config import BIOCLIP_REPO, DETECTOR_PATH, MODELS, QWEN_LOCAL, VLM_REPOS, settings


class Detector:
    def __init__(self, device=None):
        import torch
        from PytorchWildlife.models.detection import MegaDetectorV6

        self.device = device or ('mps' if torch.backends.mps.is_available() else 'cpu')
        self.model = MegaDetectorV6(device=self.device, version='MDV6-yolov10-c',
                                   weights=str(DETECTOR_PATH) if DETECTOR_PATH.is_file() else None)
        self.model.predictor.args.device = self.device
        self.model.predictor.args.verbose = False
        # This wrapper loads its backend before exposing the predictor arguments.
        self.model.predictor.model.to(self.device)
        self.model.predictor.device = torch.device(self.device)
        self.model.predictor.model.device = torch.device(self.device)

    def detect(self, frame, threshold):
        detections = self.detect_all(frame, threshold)
        return detections[detections.class_id == 0]

    def detect_all(self, frame, threshold):
        try:
            result = self.model.single_image_detection(frame, det_conf_thres=threshold)
        except (RuntimeError, NotImplementedError):
            if self.device == 'cpu':
                raise
            self.__init__('cpu')
            result = self.model.single_image_detection(frame, det_conf_thres=threshold)
        return result['detections']


class VLM:
    def __init__(self, name):
        import mlx.core as mx
        from mlx_vlm import load

        self.mx = mx
        location = str(QWEN_LOCAL) if name == 'qwen' and QWEN_LOCAL.is_dir() else VLM_REPOS[name]
        self.model, self.processor = load(location)
        self.max_tokens = settings()['vlm_max_tokens']

    def predict(self, prompt, images):
        from mlx_vlm import apply_chat_template, generate

        formatted = apply_chat_template(self.processor, self.model.config, prompt, num_images=len(images))
        output = generate(self.model, self.processor, formatted, image=images,
                          max_tokens=self.max_tokens, temperature=0.0, verbose=False)
        return output.text.strip(), getattr(output, 'peak_memory', None)

    def close(self):
        del self.model, self.processor
        gc.collect()
        self.mx.clear_cache()


class BioCLIP:
    def __init__(self, device=None):
        import open_clip
        import torch

        self.torch = torch
        self.device = device or ('mps' if torch.backends.mps.is_available() else 'cpu')
        cache_dir = str(MODELS / 'huggingface' / 'hub')
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            BIOCLIP_REPO, device=self.device, cache_dir=cache_dir)
        self.model.eval()
        self.tokenize = open_clip.get_tokenizer(BIOCLIP_REPO, cache_dir=cache_dir)

    def text_features(self, prompts):
        with self.torch.inference_mode():
            return self.model.encode_text(self.tokenize(prompts).to(self.device), normalize=True)

    def probabilities(self, images, text_features):
        with self.torch.inference_mode():
            pixels = self.torch.stack([self.preprocess(image) for image in images]).to(self.device)
            features = self.model.encode_image(pixels, normalize=True)
            logits = self.model.logit_scale.exp() * (features @ text_features.T)
            return logits.softmax(dim=-1).cpu().numpy()
