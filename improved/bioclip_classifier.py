"""Construct closed-set BioCLIP text embeddings from the documented taxonomy."""
from config import CONFIGS, read_json
from models import BioCLIP

TEMPLATES = ('common', 'scientific', 'photo')


class Classifier:
    def __init__(self, labels, templates, names=None, model=None):
        names = names if names is not None else read_json(CONFIGS / 'species_names.json')
        self.model = model if model is not None else BioCLIP()
        self.labels = labels
        self.features = {}
        for template in templates:
            prompts = []
            for label in labels:
                item = names[label]
                common = item['common']
                scientific = item['scientific'] or common
                choices = {'common': common, 'scientific': scientific,
                           'photo': f'a photo of {scientific} ({common})' if item['scientific'] else f'a photo of {common}'}
                prompts.append(choices[template])
            self.features[template] = self.model.text_features(prompts)

    def probabilities(self, images, template):
        return self.model.probabilities(images, self.features[template])
