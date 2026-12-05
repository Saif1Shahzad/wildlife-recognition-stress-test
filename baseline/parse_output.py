"""Strict recognition of the benchmark's label and confidence protocol."""
import re
import unicodedata

from config import CONFIGS, read_json


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def alias_map(labels, names_path=None):
    names = names_path or (CONFIGS / 'species_names.json')
    known = read_json(names) if names.is_file() else {}
    aliases = {normalize(label): label for label in labels}
    for label in labels:
        for alias in known.get(label, {}).get('synonyms', []):
            aliases.setdefault(normalize(alias), label)
    return aliases


def parse_output(text, aliases, allow_empty):
    unknown = {'species': None, 'is_empty': None, 'confidence': None, 'parse_error': True}
    match = re.fullmatch(r'([^|\r\n]+)\|\s*(high|low)', text.strip(), flags=re.IGNORECASE)
    if match is None:
        return unknown
    raw_label, confidence = normalize(match[1]), match[2].casefold()
    if raw_label == 'empty' and allow_empty and confidence == 'high':
        return {'species': 'none', 'is_empty': True, 'confidence': confidence, 'parse_error': False}
    if raw_label not in aliases:
        return unknown
    return {'species': aliases[raw_label], 'is_empty': False, 'confidence': confidence, 'parse_error': False}
