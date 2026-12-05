"""Local detector, VLM and BioCLIP inference adapters (MPS, CUDA, and CPU)."""
import gc

from config import BIOCLIP_REPO, DETECTOR_PATH, MODELS, QWEN_LOCAL, VLM_HF_REPOS, VLM_REPOS, settings


def default_torch_device():
    import torch

    if torch.cuda.is_available():
        return 'cuda'
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


class Detector:
    def __init__(self, device=None):
        import torch
        from PytorchWildlife.models.detection import MegaDetectorV6

        self.device = device or default_torch_device()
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
    def __init__(self, name, backend='auto'):
        self.name = name
        self.max_tokens = settings()['vlm_max_tokens']
        self.backend = self._resolve_backend(backend)
        if self.backend == 'mlx':
            import mlx.core as mx
            from mlx_vlm import load

            self.mx = mx
            location = str(QWEN_LOCAL) if name == 'qwen' and QWEN_LOCAL.is_dir() else VLM_REPOS[name]
            self.model, self.processor = load(location)
        else:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            self.torch = torch
            if name != 'qwen':
                raise ValueError(f'Transformers CUDA backend currently supports qwen, got {name!r}')
            repo = VLM_HF_REPOS[name]
            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            device_map = 'auto' if torch.cuda.is_available() else 'cpu'
            self.processor = AutoProcessor.from_pretrained(repo)
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                repo, torch_dtype=dtype, device_map=device_map
            )
            self.model.eval()

    @staticmethod
    def _resolve_backend(backend):
        if backend in ('mlx', 'transformers'):
            return backend
        try:
            import mlx.core  # noqa: F401
            import mlx_vlm  # noqa: F401
            return 'mlx'
        except ImportError:
            return 'transformers'

    def predict(self, prompt, images):
        if self.backend == 'mlx':
            from mlx_vlm import apply_chat_template, generate

            formatted = apply_chat_template(self.processor, self.model.config, prompt, num_images=len(images))
            output = generate(self.model, self.processor, formatted, image=images,
                              max_tokens=self.max_tokens, temperature=0.0, verbose=False)
            return output.text.strip(), getattr(output, 'peak_memory', None)

        content = [{'type': 'image', 'image': img} for img in images] + [{'type': 'text', 'text': prompt}]
        messages = [{'role': 'user', 'content': content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, padding=True, return_tensors='pt')
        inputs = inputs.to(self.model.device)
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=self.max_tokens, do_sample=False)
        trimmed = generated[:, inputs['input_ids'].shape[1]:]
        decoded = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
        peak_gb = (self.torch.cuda.max_memory_allocated() / (1024 ** 3)) if self.torch.cuda.is_available() else None
        return decoded, peak_gb

    def close(self):
        del self.model, self.processor
        gc.collect()
        if self.backend == 'mlx':
            self.mx.clear_cache()
        elif getattr(self, 'torch', None) is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


class BioCLIP:
    def __init__(self, device=None):
        import open_clip
        import torch

        self.torch = torch
        self.device = device or default_torch_device()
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
