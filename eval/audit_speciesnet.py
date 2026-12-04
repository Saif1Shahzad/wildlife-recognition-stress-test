"""Audit paired exact-species and broad-label results without changing any prediction."""
from collections import Counter

from config import CONFIGS, RESULTS, read_json, write_json
from dataset import select_rows
from eval.evaluate import evaluate, load_predictions
from improved.speciesnet_classifier import MODEL_DIR, label_mapping

# The saved vocabulary omits a scientific name for this exact common name.
EXACT_COMMON_NAMES = {'saddleback tamarin '}


def audit(references, rows, current, mapped, exact):
    fine = [row for row in rows if row['species'] in exact]
    broad = [row for row in rows if row['species'] not in exact]
    covered_fine = [row for row in fine if row['species'] in mapped]
    return {
        'exact_manifest_labels': sorted(exact),
        'non_species_manifest_labels': sorted(set(mapped | {r['species'] for r in rows}) - exact),
        'nonempty_n': len(rows),
        'species_level_n': len(fine),
        'mapped_nonempty_n': sum(row['species'] in mapped for row in rows),
        'mapped_species_level_n': len(covered_fine),
        'unmapped_nonempty_counts': dict(Counter(row['species'] for row in rows if row['species'] not in mapped)),
        'coarse_credit': {name: {
            'correct_broad_labels': sum(preds[r['clip_id']]['species'] == r['species'] for r in broad),
            'broad_label_clips': len(broad),
            'broad_predictions_on_species_level_clips': sum(
                preds[r['clip_id']]['species'] is not None and preds[r['clip_id']]['species'] != 'none'
                and preds[r['clip_id']]['species'] not in exact for r in fine),
            'species_level_clips': len(fine),
        } for name, preds in {'SpeciesNet': current, **references}.items()},
        'comparisons': {name: {
            'exact_species_all': evaluate(fine, current, preds),
            'exact_species_shared_taxonomy': evaluate(covered_fine, current, preds),
        } for name, preds in references.items()},
    }


def main():
    names = read_json(CONFIGS / 'species_names.json')
    exact = {label for label, entry in names.items() if len((entry['scientific'] or '').split()) >= 2}
    exact.update(EXACT_COMMON_NAMES)
    info = read_json(MODEL_DIR / 'info.json')
    model_labels = (MODEL_DIR / info['classifier_labels']).read_text().splitlines()
    model_run = read_json(RESULTS / 'improved_speciesnet.json')
    mapped = {label for label, count in model_run['taxonomy_coverage'].items() if count}
    mapping = label_mapping(names, model_labels)
    if model_run['taxonomy_coverage'] != {label: len(matches) for label, matches in mapping.items()}:
        raise ValueError('Current taxonomy mapping differs from the saved run')
    for label in exact & mapped:
        if not all(text.split(';')[5] for text in mapping[label]):
            raise ValueError(f'Coarse SpeciesNet class maps to species-level label {label!r}')
    rows = select_rows('test')
    references = {'Qwen 7B': load_predictions(RESULTS / 'baseline_qwen_baseline.json'),
                  'BioCLIP': load_predictions(RESULTS / 'improved.json')}
    test_ids = {row['clip_id'] for row in rows}
    dev_ids = {row['clip_id'] for row in select_rows('dev')}
    if test_ids & dev_ids:
        raise ValueError('Clip IDs overlap across dev and test')
    if any(test_ids - preds.keys() for preds in [model_run['predictions'], *references.values()]):
        raise ValueError('Missing test predictions')
    report = audit(references, [r for r in rows if not r['is_empty']], model_run['predictions'], mapped, exact)
    report['test_clips'] = len(rows)
    report['split_status'] = 'Exploratory follow-up on an evaluation split whose earlier results had been viewed.'
    report['audit_note'] = 'Exact-species metrics exclude clips whose target label is broad or composite. ' \
                           'Unmapped species-level targets count as wrong in all-species accuracy and are excluded only ' \
                           'from the shared-taxonomy sensitivity analysis. Broad labels never earn species credit.'
    path = RESULTS / 'speciesnet_strict_audit.json'
    write_json(path, report)
    print(path)


if __name__ == '__main__':
    main()
