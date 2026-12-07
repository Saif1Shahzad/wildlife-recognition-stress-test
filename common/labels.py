"""Build benchmark, custom, and native SpeciesNet vocabularies."""
from dataclasses import dataclass

from baseline.parse_output import alias_map, normalize
from config import CONFIGS, read_json
from dataset import vocabulary

WILDLIFE_PRESET = 'Extended wildlife'
SPECIESNET_PRESET = 'Full SpeciesNet vocabulary'
ADDITIONAL_WILDLIFE_LABELS = {
    'white-tailed deer': 'Odocoileus virginianus',
    'mule deer': 'Odocoileus hemionus',
    'European roe deer': 'Capreolus capreolus',
    'red deer': 'Cervus elaphus',
    'sika deer': 'Cervus nippon',
    'elk': 'Cervus canadensis',
    'moose': 'Alces alces',
    'deer (species uncertain)': None,
}


@dataclass(frozen=True)
class Vocabulary:
    labels: tuple[str, ...]
    names: dict
    native_speciesnet: bool = False

    def aliases(self):
        aliases = alias_map(self.labels)
        for label, entry in self.names.items():
            if entry.get('scientific'):
                aliases.setdefault(normalize(entry['scientific']), label)
        return aliases


def active_vocabulary(preset='Dataset species', text=''):
    if preset == SPECIESNET_PRESET:
        from improved.speciesnet_classifier import read_native_label_mapping

        return Vocabulary(tuple(read_native_label_mapping()), {}, native_speciesnet=True)
    known = read_json(CONFIGS / 'species_names.json')
    if preset in ('Dataset species', WILDLIFE_PRESET):
        labels = tuple(vocabulary())
        if preset == WILDLIFE_PRESET:
            extra = {label: {'common': 'deer' if taxon is None else label, 'scientific': taxon}
                     for label, taxon in ADDITIONAL_WILDLIFE_LABELS.items()}
            known.update(extra)
            labels += tuple(label for label in extra if label not in labels)
        return Vocabulary(labels, known)
    custom = {}
    normalized = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = [value.strip() for value in line.split('|')]
        if len(fields) > 2 or not fields[0] or any(len(field) > 100 for field in fields):
            raise ValueError('Enter one common name or common name | scientific name per line.')
        label = fields[0]
        key = normalize(label)
        if key in {'empty', 'none', 'uncertain'} or key in normalized:
            raise ValueError(f'Duplicate or reserved species label: {label}')
        normalized.add(key)
        provided = fields[1] if len(fields) == 2 and fields[1] else None
        custom[label] = {'common': label, 'scientific': provided or known.get(label, {}).get('scientific')}
    if not 1 <= len(custom) <= 150:
        raise ValueError('Enter between 1 and 150 unique species names.')
    return Vocabulary(tuple(custom), custom)
