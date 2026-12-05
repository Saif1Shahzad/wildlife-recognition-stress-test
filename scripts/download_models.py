"""Load cached models (download on cache miss) and exercise real inference."""
import argparse
from importlib.metadata import PackageNotFoundError, version

from config import DOCS
from models import BioCLIP, Detector, VLM


def verify(name):
    import numpy as np
    from PIL import Image

    image = Image.new('RGB', (224, 224), 'gray')
    if name == 'detector':
        detector = Detector()
        detector.detect(np.array(image), 0.25)
        return detector.device
    if name == 'bioclip':
        classifier = BioCLIP()
        classifier.probabilities([image], classifier.text_features(['a tiger', 'a leopard']))
        return classifier.device
    if name == 'speciesnet':
        from improved.speciesnet_classifier import MODEL_DIR, SpeciesNet

        if not MODEL_DIR.is_dir():
            raise FileNotFoundError(
                f'Cache google/speciesnet/pyTorch/v4.0.3a/1 into {MODEL_DIR} first'
            )
        clf = SpeciesNet(['ocelot', 'puma'])
        clf.probabilities([image], 'common')
        return f'{clf.model.device} ({len(clf.model.labels)} taxa)'
    model = VLM(name)
    try:
        text, _ = model.predict('Describe the color in one word.', [image])
        if not text:
            raise RuntimeError('The model returned no text for the smoke check')
        device_desc = str(model.mx.default_device()) if model.backend == 'mlx' else f'transformers:{model.model.device}'
        return f'{device_desc}; returned {text[:50]!r}'
    finally:
        model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', nargs='*', default=['detector', 'qwen', 'bioclip'])
    args = parser.parse_args()
    report = DOCS / 'model_availability.md'
    rows = ['| Model | Status | Evidence |', '| --- | --- | --- |']
    failed = False
    for name in args.models:
        try:
            detail = verify(name)
            status = 'OK'
        except Exception as error:
            detail = f'{type(error).__name__}: {error}'
            status = 'FAILED'
            failed = True
        row = f'| {name} | {status} | {detail.replace(chr(10), " ").replace("|", "/")} |'
        rows.append(row)
        print(row, flush=True)
        report.write_text('# Model availability\n\n' + '\n'.join(rows) + '\n', encoding='utf-8')
    for package in ('torch', 'mlx-vlm', 'transformers', 'PytorchWildlife', 'speciesnet'):
        try:
            print(f'{package}=={version(package)}')
        except PackageNotFoundError:
            print(f'{package}: not installed')
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
