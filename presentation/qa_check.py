"""Automated QA check for the generated PowerPoint presentation."""
from pathlib import Path
from zipfile import ZipFile
from lxml import etree
from pptx import Presentation

PPTX_PATH = Path(__file__).resolve().parent / 'wildlife_stress_test_presentation.pptx'
P_NS = 'http://schemas.openxmlformats.org/presentationml/2006/main'


def main():
    assert PPTX_PATH.is_file(), f'Missing {PPTX_PATH}'
    prs = Presentation(str(PPTX_PATH))
    ratio = prs.slide_width / prs.slide_height
    assert abs(ratio - (16 / 9)) < 0.01, f'Expected 16:9 ratio, got {ratio:.3f}'
    assert len(prs.slides) == 15, f'Expected 15 slides, got {len(prs.slides)}'

    word_counts = []
    for idx, slide in enumerate(prs.slides, 1):
        notes = slide.notes_slide.notes_text_frame.text.strip()
        assert len(notes) > 20, f'Slide {idx} missing substantive speaker notes'
        words = sum(
            len(shp.text_frame.text.split())
            for shp in slide.shapes
            if shp.has_text_frame
        )
        word_counts.append((idx, words))
        assert words <= 140, f'Slide {idx} too wordy ({words} words)'

        sld = slide._element
        assert sld.find(f'{{{P_NS}}}transition') is not None, f'Slide {idx} missing transition'

    with ZipFile(PPTX_PATH) as zf:
        slide_xmls = [n for n in zf.namelist() if n.startswith('ppt/slides/slide') and n.endswith('.xml')]
        for name in slide_xmls:
            etree.fromstring(zf.read(name))
        media = [n for n in zf.namelist() if n.startswith('ppt/media/')]

    print(f'QA PASSED: {len(prs.slides)} slides, 16:9 ({ratio:.3f}), {len(media)} embedded media files')
    print('Word counts per slide:', word_counts)


if __name__ == '__main__':
    main()
