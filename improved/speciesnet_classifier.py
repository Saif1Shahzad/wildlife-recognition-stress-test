"""Score crops using the native SpeciesNet vocabulary or a benchmark mapping."""
from collections import Counter
import re
import unicodedata

from config import CONFIGS, MODELS, read_json

MODEL_DIR = MODELS / 'speciesnet-v4.0.3a'
# These manifest labels describe an entire group, including its named species.
GROUPS = {
    'deer (species uncertain)': (3, {'cervidae'}),
    'capuchin monkey': (4, {'cebus', 'sapajus'}),
    'dove': (3, {'columbidae'}),
    'four-eyed opossum': (4, {'philander'}),
    'night monkey': (4, {'aotus'}),
    'olingo': (4, {'bassaricyon'}),
    'peccary': (3, {'tayassuidae'}),
    'spider monkey': (4, {'ateles'}),
    'squirrel': (3, {'sciuridae'}),
    'squirrel monkey': (4, {'saimiri'}),
    'trumpeter': (4, {'psophia'}),
    'woolly opossum': (4, {'caluromys'}),
}
ALIASES = {'dog': ('domestic dog',)}


def normalize(name):
    clean = unicodedata.normalize('NFKD', name.casefold()).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]', '', clean)


def native_label_mapping(model_labels):
    """Give each native class a unique display name while preserving its score."""
    records = [text.split(';') for text in model_labels]
    if not records or any(len(parts) != 7 for parts in records):
        raise ValueError('Unexpected SpeciesNet taxonomy format')
    names = [parts[-1] or ' '.join(filter(None, parts[4:6])) or parts[0] for parts in records]
    counts = Counter(name.casefold() for name in names)
    mapping = {}
    for name, parts in zip(names, records):
        label = name
        if counts[name.casefold()] > 1:
            taxon = ' '.join(filter(None, parts[4:6])) or next((rank for rank in reversed(parts[1:4]) if rank), parts[0])
            label = f'{name} ({taxon})'
        if label in mapping:
            label = f'{label} [{parts[0]}]'
        mapping[label] = (';'.join(parts),)
    return mapping


def read_native_label_mapping(model_dir=None):
    directory = MODEL_DIR if model_dir is None else model_dir
    try:
        info = read_json(directory / 'info.json')
        labels = (directory / info['classifier_labels']).read_text(encoding='utf-8').splitlines()
    except (OSError, ValueError, KeyError) as error:
        raise ValueError('SpeciesNet classifier labels are unavailable. Check the local model cache.') from error
    return native_label_mapping(line.strip() for line in labels)


def label_mapping(labels, model_labels, names_path=None, *, names=None):
    records = {text: text.split(';') for text in model_labels}
    if any(len(parts) != 7 for parts in records.values()):
        raise ValueError('Unexpected SpeciesNet taxonomy format')
    if names is None:
        names = read_json(names_path or (CONFIGS / 'species_names.json'))
    mapping = {}
    for label in labels:
        config = names[label]
        taxon = config['scientific']
        if label in GROUPS:
            rank, taxa = GROUPS[label]
            matches = [text for text, parts in records.items() if parts[rank] in taxa]
        else:
            scientific = [text for text, parts in records.items()
                          if taxon and normalize(' '.join(parts[4:6])) == normalize(taxon)]
            aliases = {normalize(value) for value in (label, config['common'], *ALIASES.get(label, ()))}
            matches = scientific or [text for text, parts in records.items() if normalize(parts[-1]) in aliases]
        mapping[label] = matches
    # Assign overlapping output labels to the narrower taxonomy first.
    exact = {text for label, matches in mapping.items() if label not in GROUPS for text in matches}
    return {label: [text for text in matches if label not in GROUPS or text not in exact]
            for label, matches in mapping.items()}


class SpeciesNet:
    def __init__(self, labels, names_path=None, *, names=None, model=None, native=False):
        from speciesnet.classifier import SpeciesNetClassifier
        from speciesnet.utils import BBox

        self.model = SpeciesNetClassifier(str(MODEL_DIR)) if model is None else model
        self.full_crop = BBox(xmin=0.0, ymin=0.0, width=1.0, height=1.0)
        self.native = native
        if native:
            self.mapping = native_label_mapping(self.model.labels.values())
            self.labels = list(self.mapping)
        else:
            self.labels = labels
            self.mapping = label_mapping(labels, self.model.labels.values(), names_path=names_path, names=names)
        if not any(self.mapping.values()):
            raise ValueError('SpeciesNet taxonomy did not match any project label')

    def probabilities(self, images, template):
        import numpy as np

        crops = [self.model.preprocess(image, [self.full_crop])[0] for image in images]
        result = self.model.predict('track', crops, num_classes=None)
        aligned = []
        for prediction in result['classifications_list']:
            values = dict(zip(prediction['classes'], prediction['scores']))
            aligned.append([sum(values[text] for text in self.mapping[label]) for label in self.labels])
        return np.asarray(aligned)
