"""Workspace paths and local inference caches. Import before model libraries."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models_cache'
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
DOCS = ROOT / 'docs'
CONFIGS = ROOT / 'configs'
for key, path in {
    'HF_HOME': MODELS / 'huggingface',
    'HF_HUB_CACHE': MODELS / 'huggingface' / 'hub',
    'HUGGINGFACE_HUB_CACHE': MODELS / 'huggingface' / 'hub',
    'TORCH_HOME': MODELS / 'torch',
    'YOLO_CONFIG_DIR': MODELS / 'ultralytics',
}.items():
    os.environ[key] = str(path)
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

VLM_REPOS = {'qwen': 'mlx-community/Qwen2.5-VL-7B-Instruct-4bit',
             'internvl': 'mlx-community/InternVL2_5-8B-4bit',
             'llava': 'mlx-community/llava-onevision-qwen2-7b-ov-hf-4bit'}
VLM_HF_REPOS = {'qwen': 'Qwen/Qwen2.5-VL-7B-Instruct',
                'internvl': 'OpenGVLab/InternVL2_5-8B',
                'llava': 'llava-hf/llava-onevision-qwen2-7b-ov-hf'}
QWEN_LOCAL = MODELS / 'qwen25-vl-7b-mlx'
DETECTOR_PATH = MODELS / 'torch/hub/checkpoints/MDV6-yolov10-c.pt'
BIOCLIP_REPO = 'hf-hub:imageomics/bioclip'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    from tempfile import NamedTemporaryFile

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=target.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write('\n')
            handle.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def settings():
    import yaml

    return yaml.safe_load((CONFIGS / 'pipeline.yaml').read_text(encoding='utf-8'))
