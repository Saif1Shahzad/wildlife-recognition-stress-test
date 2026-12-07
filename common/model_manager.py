"""Lazy model residency and one lock for the local accelerator."""
from collections import OrderedDict
from threading import RLock

from config import DETECTOR_PATH, QWEN_LOCAL


class ModelManager:
    def __init__(self):
        self.lock = RLock()
        self.detector = None
        self.vlm = None
        self.vlm_name = None
        self.speciesnet = None
        self.bioclip = None
        self.embeddings = OrderedDict()
        self.peak_vlm_gb = None

    def get_detector(self):
        from models import Detector

        if self.detector is None:
            if not DETECTOR_PATH.is_file():
                raise ValueError('MegaDetector weights are missing. Cache models before launching the app.')
            self.detector = Detector()
        return self.detector

    def get_vlm(self, name='qwen'):
        from models import VLM

        if self.vlm_name != name or self.vlm is None:
            if name != 'qwen' or not (QWEN_LOCAL / 'config.json').is_file():
                raise ValueError('This local app needs the verified Qwen 7B model cache.')
            if self.vlm is not None:
                self.vlm.close()
                self.vlm, self.vlm_name = None, None
            self.vlm = VLM(name)
            self.vlm_name = name
        return self.vlm

    def get_classifier(self, name, vocab, template):
        if name == 'speciesnet':
            from improved.speciesnet_classifier import MODEL_DIR, SpeciesNet

            current = self.speciesnet
            if current is None and not (MODEL_DIR / 'info.json').is_file():
                raise ValueError('SpeciesNet weights are missing. Select BioCLIP or cache SpeciesNet.')
            if current is None or current.native != vocab.native_speciesnet or tuple(current.labels) != vocab.labels:
                self.speciesnet = SpeciesNet(list(vocab.labels), names=vocab.names,
                                             model=current.model if current is not None else None,
                                             native=vocab.native_speciesnet)
            return self.speciesnet
        from improved.bioclip_classifier import Classifier
        from models import BioCLIP

        key = (vocab.labels, tuple((label, vocab.names[label].get('scientific')) for label in vocab.labels), template)
        if key not in self.embeddings:
            if self.bioclip is None:
                self.bioclip = BioCLIP()
            self.embeddings[key] = Classifier(list(vocab.labels), [template], names=vocab.names, model=self.bioclip)
            if len(self.embeddings) > 4:
                self.embeddings.popitem(last=False)
        self.embeddings.move_to_end(key)
        return self.embeddings[key]

    def cache_report(self):
        """Summarize local weight cache readiness without loading models into memory."""
        from improved.speciesnet_classifier import MODEL_DIR

        checks = [
            ('MegaDetectorV6', DETECTOR_PATH.is_file()),
            ('SpeciesNet v4.0.3a', (MODEL_DIR / 'info.json').is_file()),
            ('Qwen2.5-VL-7B', (QWEN_LOCAL / 'config.json').is_file()),
        ]
        labels = [f"{name}: {'Cached' if ready else 'Not cached'}" for name, ready in checks]
        if all(ready for _, ready in checks):
            return ' · '.join(labels) + ' — Click **Preload models** to warm GPU/CPU memory.'
        return (
            '**Offline Showcase Ready** · ' + ' · '.join(labels) + '\n\n'
            'Browse all verified Study 1 & Study 2 cases, comparisons, batch metrics, and figures without weights. '
            'To enable live video inference on new uploads, run:\n'
            '`python -m scripts.download_models detector qwen bioclip` (plus SpeciesNet if needed).'
        )

    def status(self):
        rows = []
        if self.detector is not None:
            rows.append(f'MegaDetector · {self.detector.device.upper()}')
        if self.speciesnet is not None:
            rows.append(f'SpeciesNet · {self.speciesnet.model.device.upper()}')
        if self.bioclip is not None:
            rows.append(f'BioCLIP · {self.bioclip.device.upper()}')
        if self.vlm is not None:
            gpu = str(self.vlm.mx.default_device())
            rows.append(f'Qwen 7B · {gpu}')
        if self.peak_vlm_gb:
            rows.append(f'Last Qwen inference peak · {self.peak_vlm_gb:.2f} GB')
        return '\n\n'.join(rows) if rows else self.cache_report()


MODELS = ModelManager()
