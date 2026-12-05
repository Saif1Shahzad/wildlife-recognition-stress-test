"""Preserve manifest labels and explicitly flag names with uncertain taxonomic resolution."""
from config import CONFIGS, DOCS, write_json
from dataset import vocabulary

NAMES = {
    'african elephant': 'Loxodonta', "baird's tapir": 'Tapirus bairdii', 'blue duiker': 'Philantomba monticola',
    'chimpanzee': 'Pan troglodytes', 'collared peccary': 'Dicotyles tajacu',
    'common opossum': 'Didelphis marsupialis', 'cow': 'Bos taurus',
    'crab-eating raccoon': 'Procyon cancrivorus', 'crested guan': 'Penelope purpurascens',
    'dog': 'Canis lupus familiaris', 'giant armadillo': 'Priodontes maximus',
    'great curassow': 'Crax rubra', 'iberian lynx': 'Lynx pardinus', 'jaguar': 'Panthera onca',
    'jaguarundi': 'Herpailurus yagouaroundi', 'kinkajou': 'Potos flavus',
    'ninebanded armadillo': 'Dasypus novemcinctus', 'northern tamandua': 'Tamandua mexicana',
    'ocelot': 'Leopardus pardalis', 'paca': 'Cuniculus paca', 'pacarana': 'Dinomys branickii',
    "peters's duiker": 'Cephalophus callipygus', 'puma': 'Puma concolor',
    'red brocket deer': 'Mazama americana', 'red river hog': 'Potamochoerus porcus',
    'red-billed currasow': 'Crax blumenbachii', "spix's guan": 'Penelope jacquacu',
    'tayra': 'Eira barbara', 'white-lipped peccary': 'Tayassu pecari',
    'white-nosed coati': 'Nasua narica', 'wild boar': 'Sus scrofa',
    'woolly opossum': 'Caluromys', 'reticulated giraffe': 'Giraffa reticulata',
    "grevy's zebra": 'Equus grevyi', 'plains zebra': 'Equus quagga',
}
DISPLAY = {'red-billed currasow': 'red-billed curassow', 'ninebanded armadillo': 'nine-banded armadillo'}


def main():
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    entries = {}
    for label in vocabulary():
        name = DISPLAY.get(label, label.strip())
        scientific = NAMES.get(label)
        entries[label] = {'common': name, 'scientific': scientific,
                          'synonyms': [value for value in (name, scientific) if value and value != label]}
    write_json(CONFIGS / 'species_names.json', entries)
    review = [label for label, info in entries.items() if not info['scientific'] or ' ' not in info['scientific']]
    (DOCS / 'species_label_review.md').write_text(
        '# Species labels for review\n\nThese manifest labels are retained verbatim. Confirm their taxonomic '
        'scope before replacing a broad or composite label with a scientific species name.\n\n' +
        '\n'.join(f'- `{label}`' for label in review) + '\n')
    print(f'{len(entries)} labels indexed, {len(review)} flagged for review')


if __name__ == '__main__':
    main()
