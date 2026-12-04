"""Record baseline checks, source-grouped clean/stress scores, and taxonomy mappings."""
import csv
from collections import Counter

from baseline.frame_sampling import paper_images
from baseline.parse_output import alias_map, normalize, parse_output
from config import CONFIGS, RESULTS, read_json, settings, write_json
from dataset import CLIPS, select_rows, vocabulary
from eval.evaluate import evaluate, load_predictions
from improved.speciesnet_classifier import GROUPS, MODEL_DIR, label_mapping


def main():
    params = settings()
    labels = vocabulary()
    aliases = alias_map(labels)
    exact = set(read_json(RESULTS / 'speciesnet_strict_audit.json')['exact_manifest_labels'])
    rows = {name: select_rows(name) for name in ('dev', 'test')}
    baseline_audit = {}
    for prompt in ('baseline', 'p1', 'p2'):
        saved = load_predictions(RESULTS / f'baseline_qwen_{prompt}.json')
        for clip, record in saved.items():
            parsed = parse_output(record['raw_output'], aliases, allow_empty=prompt != 'baseline')
            if any(record[key] != value for key, value in parsed.items()):
                raise ValueError(f'Saved response parses differently for {prompt} on {clip}')
        baseline_audit[prompt] = {}
        for split, truth in rows.items():
            observed = [row for row in truth if row['clip_id'] in saved]
            animals = [row for row in observed if not row['is_empty']]
            baseline_audit[prompt][split] = dict(coverage=len(observed), expected=len(truth),
                    parse_errors=sum(saved[row['clip_id']]['parse_error'] for row in observed),
                    non_empty=len(animals), correct_labels=sum(saved[row['clip_id']]['species'] == row['species']
                                                              for row in animals))
    strict = [row for row in rows['test'] if not row['is_empty'] and row['species'] in exact]
    qwen = load_predictions(RESULTS / 'baseline_qwen_baseline.json')
    speciesnet = load_predictions(RESULTS / 'improved_speciesnet.json')
    checked = Counter()
    for row in strict:
        if row['category'] != 'standard_day':
            continue
        frames = paper_images(CLIPS / row['clip_id'], params['vlm_frames'], params['vlm_long_side'])
        if len(frames) != 10 or any(max(frame.size) != 768 for frame in frames):
            raise ValueError(f"Unexpected frame input for {row['clip_id']}")
        checked[str(frames[0].size)] += 1
    cohorts = {}
    for name, flag in [('clean', False), ('stress', True)]:
        subset = [row for row in strict if (row['category'] == 'stress') == flag]
        measured = evaluate(subset, speciesnet, qwen)['overall']
        cohorts[name] = dict(n=len(subset), parent_videos=len({r.get('parent_clip', r['clip_id']) for r in subset}),
                             speciesnet_correct=sum(speciesnet[r['clip_id']]['species'] == r['species'] for r in subset),
                             qwen_correct=sum(qwen[r['clip_id']]['species'] == r['species'] for r in subset),
                             paired_gain_ci95=measured['ci95']['delta_accuracy'])
    bundle = read_json(MODEL_DIR / 'info.json')
    names = read_json(CONFIGS / 'species_names.json')
    taxa = (MODEL_DIR / bundle['classifier_labels']).read_text().splitlines()
    coverage = read_json(RESULTS / 'improved_speciesnet.json')['taxonomy_coverage']
    mapping = label_mapping(labels, taxa)
    if {label: len(matches) for label, matches in mapping.items()} != coverage:
        raise ValueError('Current taxonomy mapping differs from the saved coverage')
    with (RESULTS / 'speciesnet_taxonomy_mapping.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['manifest_label', 'strict_species_target', 'mapping_rule', 'speciesnet_taxon', 'model_class_id'])
        for label, matches in mapping.items():
            if not matches:
                writer.writerow([label, label in exact, 'unmapped', '', ''])
                continue
            for item in matches:
                identifier, _, _, family, genus, epithet, common = item.split(';')
                scientific = ' '.join([genus, epithet]).strip()
                if label in GROUPS:
                    basis = 'family group' if GROUPS[label][0] == 3 else 'genus group'
                elif names[label]['scientific'] and normalize(scientific) == normalize(names[label]['scientific']):
                    basis = 'exact scientific name'
                else:
                    basis = 'exact common name or documented synonym'
                writer.writerow([label, label in exact, basis, scientific + f' ({common}) [{family}]', identifier])
    report = {'saved_prompt_runs': baseline_audit, 'normalized_labels': len({normalize(label) for label in labels}),
              'label_aliases': len(aliases), 'frame_check': dict(checked), 'strict_clean_stress': cohorts}
    write_json(RESULTS / 'submission_baseline_audit.json', report)
    print(RESULTS / 'submission_baseline_audit.json')


if __name__ == '__main__':
    main()
