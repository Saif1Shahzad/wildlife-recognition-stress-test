"""Build the production-grade 16:9 editable PowerPoint presentation."""
from pathlib import Path
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
ASSETS = Path(__file__).resolve().parent / 'assets'
CHARTS = ASSETS / 'charts'
FA_ASSETS = ROOT / 'docs' / 'report_assets' / 'failure_analysis'
OUT_PPTX = Path(__file__).resolve().parent / 'wildlife_stress_test_presentation.pptx'

C_BG = RGBColor(0x0B, 0x11, 0x20)
C_CARD = RGBColor(0x13, 0x1C, 0x31)
C_CARD_DARK = RGBColor(0x0F, 0x17, 0x2A)
C_BORDER = RGBColor(0x1E, 0x29, 0x3B)
C_TEXT = RGBColor(0xF8, 0xFA, 0xFC)
C_MUTED = RGBColor(0x94, 0xA3, 0xB8)
C_CYAN = RGBColor(0x38, 0xBD, 0xF8)
C_INDIGO = RGBColor(0x81, 0x8C, 0xF8)
C_VIOLET = RGBColor(0xC0, 0x84, 0xFC)
C_EMERALD = RGBColor(0x34, 0xD3, 0x99)
C_AMBER = RGBColor(0xFB, 0xBF, 0x24)
C_CORAL = RGBColor(0xFB, 0x71, 0x85)

FONT = 'Segoe UI'
P_NS = 'http://schemas.openxmlformats.org/presentationml/2006/main'


def set_bg(slide, color=C_BG):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_color=C_CARD, border_color=C_BORDER, border_pt=1.25, radius=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius and shp.adjustments:
        shp.adjustments[0] = 0.06
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    return shp


def add_text(slide, x, y, w, h, text, size=14, color=C_TEXT, bold=False, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def add_card_text(shape, title, lines, title_color=C_CYAN, title_size=14, body_size=11.5):
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.18)
    tf.margin_right = Inches(0.16)
    tf.margin_top = Inches(0.14)
    tf.margin_bottom = Inches(0.12)

    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT
    r0.font.size = Pt(title_size)
    r0.font.bold = True
    r0.font.color.rgb = title_color

    for line in lines:
        p = tf.add_paragraph()
        p.space_before = Pt(5)
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(body_size)
        r.font.color.rgb = C_TEXT


def add_header(slide, kicker, title, slide_num, total=15):
    set_bg(slide)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(0.38), Inches(0.55), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_CYAN
    bar.line.fill.background()
    add_text(slide, 1.25, 0.25, 8.0, 0.3, kicker.upper(), size=10.5, color=C_CYAN, bold=True)
    add_text(slide, 0.6, 0.56, 11.8, 0.55, title, size=23, color=C_TEXT, bold=True)
    add_text(slide, 0.6, 7.08, 9.5, 0.28, 'Wildlife Recognition Stress Test  |  Real-Wild-VLM vs. Detector-First Specialists',
             size=9.5, color=C_MUTED)
    add_text(slide, 11.6, 7.08, 1.13, 0.28, f'{slide_num} / {total}', size=9.5, color=C_MUTED, align=PP_ALIGN.RIGHT)


def add_arrow(slide, x, y, w=0.35, h=0.28, color=C_CYAN):
    arr = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    arr.fill.solid()
    arr.fill.fore_color.rgb = color
    arr.line.fill.background()
    return arr


def set_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def add_fade_transition_and_entrance(slide, shape_ids):
    """Add PowerPoint fade transition and sequential entrance animations to key shapes."""
    sld = slide._element
    # Remove any prior transition/timing
    for tag in ('transition', 'timing'):
        old = sld.find(f'{{{P_NS}}}{tag}')
        if old is not None:
            sld.remove(old)

    trans = etree.Element(f'{{{P_NS}}}transition', spd='med')
    etree.SubElement(trans, f'{{{P_NS}}}fade')
    sld.append(trans)

    if not shape_ids:
        return
    timing = etree.SubElement(sld, f'{{{P_NS}}}timing')
    tnLst = etree.SubElement(timing, f'{{{P_NS}}}tnLst')
    root_par = etree.SubElement(tnLst, f'{{{P_NS}}}par')
    root_cTn = etree.SubElement(root_par, f'{{{P_NS}}}cTn', id='1', dur='indefinite', restart='never', nodeType='tmRoot')
    root_child = etree.SubElement(root_cTn, f'{{{P_NS}}}childTnLst')
    seq = etree.SubElement(root_child, f'{{{P_NS}}}seq', concurrent='1', nextAc='seek')
    seq_cTn = etree.SubElement(seq, f'{{{P_NS}}}cTn', id='2', dur='indefinite', nodeType='mainSeq')
    seq_child = etree.SubElement(seq_cTn, f'{{{P_NS}}}childTnLst')

    node_id = 3
    for idx, spid in enumerate(shape_ids[:6]):
        outer = etree.SubElement(seq_child, f'{{{P_NS}}}par')
        outer_cTn = etree.SubElement(outer, f'{{{P_NS}}}cTn', id=str(node_id), fill='hold')
        node_id += 1
        st = etree.SubElement(outer_cTn, f'{{{P_NS}}}stCondLst')
        etree.SubElement(st, f'{{{P_NS}}}cond', delay='0' if idx == 0 else '180')
        inner_lst = etree.SubElement(outer_cTn, f'{{{P_NS}}}childTnLst')
        inner = etree.SubElement(inner_lst, f'{{{P_NS}}}par')
        inner_cTn = etree.SubElement(inner, f'{{{P_NS}}}cTn', id=str(node_id), presetID='10',
                                     presetClass='entr', presetSubtype='0', fill='hold',
                                     nodeType='withEffect' if idx > 0 else 'afterEffect')
        node_id += 1
        st2 = etree.SubElement(inner_cTn, f'{{{P_NS}}}stCondLst')
        etree.SubElement(st2, f'{{{P_NS}}}cond', delay='0')
        eff_lst = etree.SubElement(inner_cTn, f'{{{P_NS}}}childTnLst')
        anim_set = etree.SubElement(eff_lst, f'{{{P_NS}}}set')
        cBhvr = etree.SubElement(anim_set, f'{{{P_NS}}}cBhvr')
        set_cTn = etree.SubElement(cBhvr, f'{{{P_NS}}}cTn', id=str(node_id), dur='1', fill='hold')
        node_id += 1
        st3 = etree.SubElement(set_cTn, f'{{{P_NS}}}stCondLst')
        etree.SubElement(st3, f'{{{P_NS}}}cond', delay='0')
        tgt = etree.SubElement(cBhvr, f'{{{P_NS}}}tgtEl')
        etree.SubElement(tgt, f'{{{P_NS}}}spTgt', spid=str(spid))
        attrLst = etree.SubElement(cBhvr, f'{{{P_NS}}}attrNameLst')
        etree.SubElement(attrLst, f'{{{P_NS}}}attrName').text = 'style.visibility'
        to_el = etree.SubElement(anim_set, f'{{{P_NS}}}to')
        etree.SubElement(to_el, f'{{{P_NS}}}strVal', val='visible')


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # --- SLIDE 1: Hero Title ---
    s1 = prs.slides.add_slide(blank)
    set_bg(s1)
    add_rect(s1, 0.7, 0.85, 0.08, 2.3, fill_color=C_CYAN, border_color=None, radius=False)
    add_text(s1, 1.0, 0.82, 10.5, 0.4, 'COMPUTER VISION RESEARCH & STRESS-TEST AUDIT', size=12, color=C_CYAN, bold=True)
    add_text(s1, 1.0, 1.25, 11.4, 1.2, 'Wildlife Recognition Stress Test', size=40, color=C_TEXT, bold=True)
    add_text(s1, 1.0, 2.25, 11.2, 0.75,
             'Detector-First Specialist Pipelines vs. Real-Wild-VLM Qwen2.5-VL-7B\nAcross Camera-Trap, Aerial Drone, Empty, and Degraded Footage',
             size=16, color=C_MUTED)

    kpis = [
        ('2.0x', 'Exact Label Accuracy\n18.6% → 37.2% (43.3% strict)', C_EMERALD),
        ('+26.4 pp', 'Controlled Stress Gain\n13.9% → 40.3% (95% CI +9.7..+44.4)', C_CYAN),
        ('10.7x', 'Faster Runtime\n24.74s → 2.32s per clip', C_VIOLET),
    ]
    ids1 = []
    for idx, (num, desc, col) in enumerate(kpis):
        card = add_rect(s1, 1.0 + idx * 3.85, 3.65, 3.55, 1.95, fill_color=C_CARD, border_color=col, border_pt=2.0)
        add_text(s1, 1.22 + idx * 3.85, 3.88, 3.1, 0.65, num, size=34, color=col, bold=True)
        add_text(s1, 1.22 + idx * 3.85, 4.65, 3.1, 0.75, desc, size=12, color=C_TEXT)
        ids1.append(card.shape_id)

    add_text(s1, 1.0, 6.25, 11.4, 0.55,
             'Saif Shahzad & Shahoud Shahid   |   github.com/Saif1Shahzad/wildlife-recognition-stress-test',
             size=12, color=C_MUTED)
    add_fade_transition_and_entrance(s1, ids1)
    set_notes(s1, 'Welcome. We stress-tested a local Real-Wild-VLM Qwen2.5-VL-7B baseline against detector-first specialist pipelines on 312 wildlife clips. Replacing full-frame VLM prompting with MegaDetectorV6 + SpeciesNet doubles species accuracy while cutting latency 10.7x.')

    # --- SLIDE 2: The Problem (2x2 Visual Matrix) ---
    s2 = prs.slides.add_slide(blank)
    add_header(s2, '01 / Problem Overview', 'Why Wildlife Recognition Breaks in the Wild', 2)
    quads = [
        ('EMPTY TRIGGER FLOOD', 'Caltech camera traps fire on swaying branches & shadows.\nPlain VLMs hallucinate 100% false positives; strict rejection drops real animals.', C_CORAL),
        ('NIGHT INFRARED & LOW LIGHT', 'Monochrome IR eliminates color cues.\nGeneral VLMs collapse visually similar mammals onto frequent priors (squirrel).', C_INDIGO),
        ('CAMOUFLAGE & FOLIAGE OCCLUSION', 'Small animals occupy tiny patches inside cluttered 768px frames.\nSingle-frame detectors miss 9.5% of camouflaged targets.', C_AMBER),
        ('AERIAL DOMAIN SHIFT & HERDS', 'Top-down drone footage alters silhouettes and packs 2–21 animals/clip.\nGround-trained classifiers degrade sharply from overhead angles.', C_CYAN),
    ]
    ids2 = []
    for i, (t, body, col) in enumerate(quads):
        col_idx, row_idx = i % 2, i // 2
        c = add_rect(s2, 0.6 + col_idx * 6.15, 1.4 + row_idx * 2.75, 5.9, 2.45, fill_color=C_CARD, border_color=col, border_pt=2.0)
        add_card_text(c, t, [body], title_color=col, title_size=15, body_size=12.5)
        ids2.append(c.shape_id)
    add_fade_transition_and_entrance(s2, ids2)
    set_notes(s2, 'Four field conditions defeat naive wildlife VLMs: empty background triggers, monochrome infrared night scenes, heavy foliage occlusion/camouflage, and overhead drone herds.')

    # --- SLIDE 3: Project Poster ---
    s3 = prs.slides.add_slide(blank)
    add_header(s3, '02 / Project Poster', 'End-to-End Project Poster Summary', 3)
    s3.shapes.add_picture(str(ASSETS / 'project_poster.png'), Inches(0.85), Inches(1.25), width=Inches(11.6))
    add_fade_transition_and_entrance(s3, [])
    set_notes(s3, 'This poster synthesizes our problem, 312-clip dataset, detector-first architecture, recorded test improvements, open domain boundaries, and MoLab GPU queue.')

    # --- SLIDE 4: Dataset & Stress Benchmark ---
    s4 = prs.slides.add_slide(blank)
    add_header(s4, '03 / Dataset & Stress Benchmark', '312 Grouped Clips Across 7 Real and Synthetic Conditions', 4)
    s4.shapes.add_picture(str(CHARTS / 'dark_dataset.png'), Inches(0.55), Inches(1.32), width=Inches(12.2))
    pills = [
        ('0 LEAKS', 'Grouped by parent clip, KABR video event, and Caltech camera ID', C_EMERALD),
        ('4 STRESS TRANSFORMS', 'Low-light (gamma 2.5), 15x1 motion blur, 4x downscale, 22% occlusion', C_AMBER),
        ('LONG-TAIL SHIFT', '26/51 clean singletons; 30/51 species appear only in test', C_CORAL),
    ]
    ids4 = []
    for idx, (h, txt, col) in enumerate(pills):
        c = add_rect(s4, 0.6 + idx * 4.1, 5.78, 3.9, 1.05, fill_color=C_CARD, border_color=col, border_pt=1.5)
        add_card_text(c, h, [txt], title_color=col, title_size=12.5, body_size=10.5)
        ids4.append(c.shape_id)
    add_fade_transition_and_entrance(s4, ids4)
    set_notes(s4, 'We built a leakage-free 94-dev / 218-test benchmark combining 120 SA-FARI clips, 120 seeded stress variants, 50 Caltech empty bursts, and 22 KABR drone clips. Category-only stratification leaves 30 of 51 species solely in test.')

    # --- SLIDE 5: Baseline Architecture ---
    s5 = prs.slides.add_slide(blank)
    add_header(s5, '04 / Baseline Methodology', 'Faithful Real-Wild-VLM + SA-FARI Counting Baseline', 5)
    b_in = add_rect(s5, 0.6, 2.65, 2.0, 1.6, fill_color=C_CARD, border_color=C_CYAN, border_pt=2)
    add_card_text(b_in, 'RAW VIDEO', ['312 .mp4 clips', 'Camera-trap & drone'], title_color=C_CYAN, title_size=13, body_size=11)

    add_arrow(s5, 2.75, 2.55, 0.35, 0.25, C_CYAN)
    add_arrow(s5, 2.75, 3.95, 0.35, 0.25, C_INDIGO)

    b_samp = add_rect(s5, 3.25, 1.55, 2.7, 1.75, fill_color=C_CARD, border_color=C_CYAN, border_pt=2)
    add_card_text(b_samp, 'SEGMENT SAMPLER', ['10 segment-center frames', 'Long side resized to 768 px'], title_color=C_CYAN, title_size=13, body_size=11)

    add_arrow(s5, 6.1, 2.3, 0.35, 0.25, C_VIOLET)
    b_vlm = add_rect(s5, 6.6, 1.55, 3.1, 1.75, fill_color=C_CARD, border_color=C_VIOLET, border_pt=2)
    add_card_text(b_vlm, 'QWEN2.5-VL-7B (4-BIT)', ['Greedy 48-tok MLX / CUDA', 'Prompts: baseline | p1 | p2', '51 labels + NFKC alias parser'], title_color=C_VIOLET, title_size=13, body_size=11)

    b_det = add_rect(s5, 3.25, 3.65, 2.7, 1.75, fill_color=C_CARD, border_color=C_INDIGO, border_pt=2)
    add_card_text(b_det, 'MEGADETECTOR V6', ['MDV6-yolov10-c', '15 uniform frames, conf>=0.25'], title_color=C_INDIGO, title_size=13, body_size=11)

    add_arrow(s5, 6.1, 4.4, 0.35, 0.25, C_INDIGO)
    b_trk = add_rect(s5, 6.6, 3.65, 3.1, 1.75, fill_color=C_CARD, border_color=C_INDIGO, border_pt=2)
    add_card_text(b_trk, 'BYTETRACK COUNTER', ['SA-FARI track counting', 'det_track_count baseline'], title_color=C_INDIGO, title_size=13, body_size=11)

    add_arrow(s5, 9.85, 2.3, 0.35, 0.25, C_CORAL)
    add_arrow(s5, 9.85, 4.4, 0.35, 0.25, C_INDIGO)
    b_out = add_rect(s5, 10.35, 2.05, 2.35, 2.85, fill_color=RGBColor(0x22, 0x11, 0x1C), border_color=C_CORAL, border_pt=2.2)
    add_card_text(b_out, 'BASELINE TEST', ['18.6% Exact Acc', '0.0% Empty F1', '1.22 Count MAE', '24.74 s / clip'], title_color=C_CORAL, title_size=13.5, body_size=12)

    add_text(s5, 0.6, 5.95, 12.1, 0.7,
             'Strict isolation verified by AST check (baseline/ has 0 imports from improved/). Deviations logged in docs/baseline_deviations.md.',
             size=11.5, color=C_MUTED)
    add_fade_transition_and_entrance(s5, [b_in.shape_id, b_samp.shape_id, b_vlm.shape_id, b_det.shape_id, b_trk.shape_id, b_out.shape_id])
    set_notes(s5, 'Our baseline follows Deng et al. (Real-Wild-VLM) for 10x768px segment-center sampling and prompt structure, paired with SA-FARI MegaDetectorV6 + ByteTrack counting. All baseline code is isolated from improved/.')

    # --- SLIDE 6: Baseline Failure Analysis (Quantitative) ---
    s6 = prs.slides.add_slide(blank)
    add_header(s6, '05 / Baseline Failure Analysis', 'Non-Empty Bias, Over-Rejection Paradox, and Daytime Collapse', 6)
    s6.shapes.add_picture(str(CHARTS / 'dark_failures.png'), Inches(0.55), Inches(1.32), width=Inches(12.2))
    notes6 = [
        ('PLAIN BIAS', '35/35 empty test clips hallucinated as animals (100% FPR).', C_CORAL),
        ('p1/p2 PARADOX', 'Dev p1/p2 cut empty FPs, but reject 58–75% of real animals; unrun on test (0/218).', C_AMBER),
        ('DAYTIME INVERSION', 'Test standard_day (4.8%) trails low_light (19.0%) due to clutter & squirrel prior.', C_CYAN),
    ]
    ids6 = []
    for idx, (t, b, col) in enumerate(notes6):
        c = add_rect(s6, 0.6 + idx * 4.1, 5.78, 3.9, 1.05, fill_color=C_CARD, border_color=col, border_pt=1.5)
        add_card_text(c, t, [b], title_color=col, title_size=12, body_size=10.5)
        ids6.append(c.shape_id)
    add_fade_transition_and_entrance(s6, ids6)
    set_notes(s6, 'On dev, enabling EMPTY|High kills false positives but rejects 74.7% (p1) and 58.2% (p2) of true animals. On test, plain Qwen drops to 4.8% on clean standard_day clips while guessing squirrel on cluttered small mammals.')

    # --- SLIDE 7: Real Failure Frames from Repository ---
    s7 = prs.slides.add_slide(blank)
    add_header(s7, '06 / Visual Failure Evidence', 'Real Failure Frames & Metadata Audit Discovery', 7)
    panels = [
        (FA_ASSETS / '001.png', 'DETECTOR MISS (BLUR)', 'sa_fari_000160_blur: fast dark tail misses single-pass detection.', C_CORAL),
        (FA_ASSETS / '015.png', 'CURATION FINDING (MISLABELED IR)', 'sa_fari_000542 is tagged standard_day despite monochrome night IR frames.', C_AMBER),
        (FA_ASSETS / '065.png', 'LOW-LIGHT & DOWNSCALE', 'Severe darkening/4x blur removes diagnostic pelage & tail features.', C_CYAN),
    ]
    ids7 = []
    for idx, (img_p, title, caption, col) in enumerate(panels):
        card = add_rect(s7, 0.55 + idx * 4.15, 1.35, 3.95, 5.35, fill_color=C_CARD, border_color=col, border_pt=1.8)
        add_text(s7, 0.72 + idx * 4.15, 1.5, 3.6, 0.35, title, size=12.5, color=col, bold=True)
        if img_p.is_file():
            s7.shapes.add_picture(str(img_p), Inches(0.68 + idx * 4.15), Inches(1.98), width=Inches(3.68))
        add_text(s7, 0.72 + idx * 4.15, 5.55, 3.6, 1.0, caption, size=11, color=C_TEXT)
        ids7.append(card.shape_id)
    add_fade_transition_and_entrance(s7, ids7)
    set_notes(s7, 'These are genuine contact sheets from docs/report_assets/failure_analysis/. Notably, 015.png exposed that sa_fari_000542 is monochrome infrared footage despite its standard_day metadata tag.')

    # --- SLIDE 8: Improved Architecture ---
    s8 = prs.slides.add_slide(blank)
    add_header(s8, '07 / Improved Architecture', 'Detector-First Specialist Pipeline with Label-Free Viewpoint Routing', 8)
    stages = [
        ('1. DETECT', 'MegaDetectorV6\n+ Adaptive SAHI\n(512px tiles)', C_INDIGO),
        ('2. EMPTY GATE', 'Temporal Support\n+ Static-Box\nSuppression', C_EMERALD),
        ('3. TRACK + IR', 'ByteTrack Merger\n+ LAB CLAHE\n+ Top-K Sharp', C_AMBER),
        ('4. ROUTE', 'ViewpointRouter\n(BioCLIP Zero-Shot,\nNo GT Leakage)', C_VIOLET),
        ('5. CLASSIFY', 'Ground: SpeciesNet\nAerial: BioCLIP\n+ Track Vote', C_EMERALD),
    ]
    ids8 = []
    for idx, (t, body, col) in enumerate(stages):
        x0 = 0.55 + idx * 2.52
        c = add_rect(s8, x0, 1.75, 2.22, 2.75, fill_color=C_CARD, border_color=col, border_pt=2.2)
        add_card_text(c, t, [body], title_color=col, title_size=13.5, body_size=11.5)
        ids8.append(c.shape_id)
        if idx < len(stages) - 1:
            add_arrow(s8, x0 + 2.26, 2.95, 0.22, 0.24, col)

    fast = add_rect(s8, 0.55, 4.9, 12.2, 1.55, fill_color=RGBColor(0x06, 0x28, 0x1E), border_color=C_EMERALD, border_pt=1.8)
    add_card_text(fast, 'WHY THIS ARCHITECTURE WORKS',
                  ['Empty clips exit immediately at Stage 2 (zero classifier cost). Camera-trap crops go to SpeciesNet (43.3% strict); overhead aerial clips route automatically to BioCLIP (73.3% aerial) without reading ground-truth categories.'],
                  title_color=C_EMERALD, title_size=13, body_size=12)
    add_fade_transition_and_entrance(s8, ids8)
    set_notes(s8, 'Our improved architecture separates localization, temporal empty rejection, crop quality selection, and viewpoint-routed specialist classification. Ground-truth category leakage from earlier VLM prototypes is completely removed.')

    # --- SLIDE 9: Targeted Engineering Modules ---
    s9 = prs.slides.add_slide(blank)
    add_header(s9, '08 / Targeted Engineering Solutions', 'Mapping Each Baseline Failure to an Isolated CV Module', 9)
    mods = [
        ('EMPTY FALSE POSITIVES (26/35 CLIPS) → temporal_gate.py',
         'Requires multi-frame support (peak >= 0.65 or >= 2 frames >= 0.40) and drops static background boxes (IoU >= 0.92).', C_EMERALD),
        ('AERIAL REGRESSION (33.3% vs 73.3%) → viewpoint_router.py',
         'Zero-shot BioCLIP prompt routes overhead drone frames to BioCLIP and camera traps to SpeciesNet (--classifier hybrid).', C_VIOLET),
        ('SMALL / CAMOUFLAGED MISSES (9.5%) → adaptive_sahi.py',
         'Triggers 512x512 overlapping tiles + NMS only when full-frame detections fall below 0.35 confidence.', C_CYAN),
        ('NIGHT IR & OCCLUDED TRACKS → ir_enhance.py + track_merger.py',
         'Detects low-saturation/dark crops (S<15 or V<55) for LAB CLAHE; prunes 1-frame noise and stitches 15-frame gaps.', C_AMBER),
    ]
    ids9 = []
    for i, (t, b, col) in enumerate(mods):
        cx, cy = i % 2, i // 2
        c = add_rect(s9, 0.6 + cx * 6.15, 1.45 + cy * 2.65, 5.9, 2.35, fill_color=C_CARD, border_color=col, border_pt=2)
        add_card_text(c, t, [b], title_color=col, title_size=13, body_size=12)
        ids9.append(c.shape_id)
    add_fade_transition_and_entrance(s9, ids9)
    set_notes(s9, 'Every module in improved/ maps to an observed failure mode, is toggleable via CLI flags and configs/pipeline.yaml, and passes local unit tests.')

    # --- SLIDE 10: Comparative Results ---
    s10 = prs.slides.add_slide(blank)
    add_header(s10, '09 / Experimental Results', 'SpeciesNet Doubles Strict Accuracy Across Clean & Stress Clips', 10)
    s10.shapes.add_picture(str(CHARTS / 'dark_comparative.png'), Inches(0.55), Inches(1.35), width=Inches(8.5))
    side = [
        ('ALL 183 NON-EMPTY', 'SpeciesNet: 37.2%\nQwen 7B: 18.6%\nBioCLIP: 17.5%\nContext Qwen: 14.2%', C_EMERALD),
        ('COUNTING & EMPTY', 'Count MAE: 1.22 → 0.99\nEmpty F1: 0.0% → 36.4%\n(0.40 gate grid ceiling)', C_CYAN),
        ('STATISTICAL RIGOR', '1,000-resample grouped\npaired bootstrap CIs.\nExploratory reused split.', C_AMBER),
    ]
    ids10 = []
    for idx, (t, b, col) in enumerate(side):
        c = add_rect(s10, 9.25, 1.38 + idx * 1.78, 3.5, 1.58, fill_color=C_CARD, border_color=col, border_pt=1.8)
        add_card_text(c, t, [b], title_color=col, title_size=12, body_size=11)
        ids10.append(c.shape_id)
    add_fade_transition_and_entrance(s10, ids10)
    set_notes(s10, 'On 134 strict species-level clips, SpeciesNet gains +23.9 percentage points (95% CI +9.7 to +38.2 pp), with +26.4 pp on synthetic stress variants. We disclose clearly that the 218-clip split was reused.')

    # --- SLIDE 11: Trade-Offs & Confirmatory Ablation Ladder ---
    s11 = prs.slides.add_slide(blank)
    add_header(s11, '10 / Confirmatory Ablations & Trade-Offs', 'RTX PRO 6000 Public Confirmatory Ladder (n=130 Disjoint Clips)', 11)
    s11.shapes.add_picture(str(CHARTS / 'dark_confirmatory.png'), Inches(0.55), Inches(1.38), width=Inches(8.55))
    tcards = [
        ('A3b BEST CONFIG (0.28s)', 'SpeciesNet + TemporalGate keeps 52.0% acc (71.8% clean) & lifts Empty F1 32.1% → 43.1%, MAE 0.59.', C_EMERALD),
        ('HONEST NEGATIVE ABLATIONS', 'Untuned Hybrid router (44%) & SAHI+CLAHE (42%) hurt SpeciesNet crops; pruned from default.', C_AMBER),
        ('SYMMETRIC p1/p2 CHECK', 'Public p1 (26%) & p2 (31%) confirm VLM rejection still loses 16–21 pp accuracy vs plain Qwen (47%).', C_CYAN),
    ]
    ids11 = []
    for idx, (t, b, col) in enumerate(tcards):
        c = add_rect(s11, 9.25, 1.38 + idx * 1.78, 3.5, 1.58, fill_color=C_CARD, border_color=col, border_pt=1.8)
        add_card_text(c, t, [b], title_color=col, title_size=11.8, body_size=10.5)
        ids11.append(c.shape_id)
    add_fade_transition_and_entrance(s11, ids11)
    set_notes(s11, 'Running the full A0-A7 ablation ladder on 130 unseen public Caltech+KABR clips on MoLab RTX PRO 6000 proved A3b_speciesnet_temporal achieves the best accuracy (52%, 71.8% clean), cuts MAE to 0.59, and lifts Empty F1 +11 pp, while honestly identifying negative ablations on untuned SAHI/CLAHE and ViewpointRouter.')

    # --- SLIDE 12: Live Demonstration Walkthrough ---
    s12 = prs.slides.add_slide(blank)
    add_header(s12, '11 / Live Demonstration', 'Offline + Live Gradio Demo Workflow (demo/app.py)', 12)
    steps = [
        ('1. NORMAL CLIP', 'Select daytime clip.\nVerify fast track ID & correct species.', C_CYAN),
        ('2. CHALLENGING CLIP', 'Load night IR or stress variant.\nInspect failure sheet & metadata.', C_AMBER),
        ('3. BASELINE FAILURE', 'Show Qwen hallucination on empty\nor clutter confusion (24.7s).', C_CORAL),
        ('4. IMPROVED OUTPUT', 'Show SpeciesNet/Hybrid tracks,\n2.3s latency & stage timings.', C_EMERALD),
    ]
    ids12 = []
    for idx, (t, b, col) in enumerate(steps):
        x0 = 0.6 + idx * 3.12
        c = add_rect(s12, x0, 1.55, 2.82, 2.6, fill_color=C_CARD, border_color=col, border_pt=2)
        add_card_text(c, t, [b], title_color=col, title_size=13, body_size=11.5)
        ids12.append(c.shape_id)
        if idx < 3:
            add_arrow(s12, x0 + 2.86, 2.7, 0.22, 0.24, col)

    demo_box = add_rect(s12, 0.6, 4.55, 12.1, 2.0, fill_color=C_CARD_DARK, border_color=C_CYAN, border_pt=1.6)
    add_card_text(demo_box, 'THREE INTEGRATED TABS IN python -m demo.app',
                  ['Tab 1: Curated Offline Failure Explorer (312 manifest entries + 65 dev contact sheets, instant zero-stall presentation backup).',
                   'Tab 2: Live Video Upload & Inference (hybrid/SpeciesNet/BioCLIP + toggles for temporal gate, SAHI, IR CLAHE, track merge).',
                   'Tab 3: Benchmark Results & High-DPI Figures Dashboard.'],
                  title_color=C_CYAN, title_size=13, body_size=11.5)
    add_fade_transition_and_entrance(s12, ids12)
    set_notes(s12, 'During the live demo we launch python -m demo.app. Tab 1 provides an instant offline backup with real manifest clips and failure sheets, while Tab 2 runs live video inference when weights are cached.')

    # --- SLIDE 13: Iteration Plan & Completed Work ---
    s13 = prs.slides.add_slide(blank)
    add_header(s13, '12 / Iteration Plan & Progress', 'Three-Phase Delivery: Completed Core vs. MoLab GPU Queue', 13)
    cols = [
        ('PHASE 1: COMPLETED (VERIFIED)',
         ['• 312-clip grouped dataset & splits (0 leaks)',
          '• Qwen dev (94) + plain test (218) baselines',
          '• BioCLIP, Context Qwen & SpeciesNet test runs',
          '• Strict taxonomy & bootstrap CI audit'], C_EMERALD),
        ('PHASE 2: COMPLETED (THIS RELEASE)',
         ['• Cross-platform fixes (fcntl, CUDA, HF VLM)',
          '• 5 new CV modules + label-free ViewpointRouter',
          '• 32 pytest tests passing locally',
          '• Gradio demo, Report PDF, Poster & Slides'], C_CYAN),
        ('PHASE 3: CONFIRMED ON MOLAB GPU',
         ['• 130-clip public A0–A7 ablations complete (RTX PRO 6000)',
          '• A3b_speciesnet_temporal: 52.0% acc (71.8% clean), 0.59 MAE',
          '• Tracked results/summary/ & before/after PNGs committed',
          '• Optional: re-run SA-FARI p1/p2 when 120 clips mounted'], C_VIOLET),
    ]
    ids13 = []
    for idx, (t, lines, col) in enumerate(cols):
        c = add_rect(s13, 0.6 + idx * 4.15, 1.45, 3.9, 5.1, fill_color=C_CARD, border_color=col, border_pt=2)
        add_card_text(c, t, lines, title_color=col, title_size=13, body_size=11.8)
        ids13.append(c.shape_id)
    add_fade_transition_and_entrance(s13, ids13)
    set_notes(s13, 'We clearly separate completed experimental runs, newly implemented and unit-tested modules/deliverables in this release, and GPU-dependent confirmatory runs packaged in notebooks/molab_gpu_experiments.py.')

    # --- SLIDE 14: Governance, Mid-Eval Feedback & Forms ---
    s14 = prs.slides.add_slide(blank)
    add_header(s14, '13 / Academic Governance & Forms', 'Mid-Evaluation Actions & Handbook Forms (4, 5, 10, 13)', 14)
    g1 = add_rect(s14, 0.6, 1.45, 5.9, 5.1, fill_color=C_CARD, border_color=C_CYAN, border_pt=1.8)
    add_card_text(g1, 'TECHNICAL AUDIT ACTIONS COMPLETED',
                  ['• Separated baseline/ from improved/ (0 cross-imports)',
                   '• Replaced oracle aerial category branching with ViewpointRouter',
                   '• Added temporal empty gating, SAHI, IR CLAHE & track merging',
                   '• Documented test-set reuse honestly in submission_audit.md',
                   '• Added cross-platform locking & 32 automated tests'],
                  title_color=C_CYAN, title_size=13.5, body_size=11.5)

    g2 = add_rect(s14, 6.8, 1.45, 5.9, 5.1, fill_color=C_CARD, border_color=C_AMBER, border_pt=1.8)
    add_card_text(g2, 'REQUIRED FORMS & ADMIN ARTIFACTS',
                  ['• Form 4 (Proposal / Scope): Technical baseline & metrics aligned',
                   '• Form 5 (Progress / Log): Traceable in docs/WORKLOG.md',
                   '• Form 10 (Final Report Sign-off): PDF compiled; awaits advisor sign-off',
                   '• Form 13 (Panel Evaluation): Poster, slides & demo ready',
                   '• Note: Signed university PDFs & mid-eval minutes are maintained externally outside GitHub.'],
                  title_color=C_AMBER, title_size=13.5, body_size=11.5)
    add_fade_transition_and_entrance(s14, [g1.shape_id, g2.shape_id])
    set_notes(s14, 'For academic compliance, we do not fabricate signed university forms inside GitHub; technical evidence maps cleanly to Forms 4, 5, 10, and 13 while signed administrative paperwork stays in the university portal.')

    # --- SLIDE 15: Key Findings & Conclusion ---
    s15 = prs.slides.add_slide(blank)
    add_header(s15, '14 / Key Findings & Conclusion', 'Three Evidence-Backed Takeaways for Field Wildlife AI', 15)
    takes = [
        ('01', 'DECOUPLE DETECTION FROM TAXONOMY',
         'Full-frame 7B VLMs cost 24.7s/clip and confuse small mammals. MegaDetector gating cuts runtime >10x and eliminates empty classifier calls.', C_CYAN),
        ('02', 'MATCH CLASSIFIER TO VIEWPOINT',
         'SpeciesNet doubles strict ground accuracy (43.3% vs 19.4%, +26.4 pp stress) while BioCLIP preserves overhead aerial recognition (73.3%).', C_EMERALD),
        ('03', 'CONFIRM ON FRESH DATA & ABLATE HONESTLY',
         'Temporal gating, SAHI, IR CLAHE, and test p1/p2 runs are ready in our MoLab Marimo GPU notebook to verify confirmatory gains cleanly.', C_VIOLET),
    ]
    ids15 = []
    for idx, (num, title, body, col) in enumerate(takes):
        y0 = 1.45 + idx * 1.62
        c = add_rect(s15, 0.6, y0, 12.1, 1.38, fill_color=C_CARD, border_color=col, border_pt=1.8)
        add_text(s15, 0.85, y0 + 0.25, 0.9, 0.8, num, size=28, color=col, bold=True)
        add_text(s15, 1.85, y0 + 0.16, 10.6, 0.35, title, size=14, color=col, bold=True)
        add_text(s15, 1.85, y0 + 0.54, 10.6, 0.72, body, size=12, color=C_TEXT)
        ids15.append(c.shape_id)
    add_text(s15, 0.6, 6.45, 12.1, 0.4,
             'Repository: github.com/Saif1Shahzad/wildlife-recognition-stress-test   |   32 pytest passing   |   Demo + Report + Marimo GPU ready',
             size=11.5, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_fade_transition_and_entrance(s15, ids15)
    set_notes(s15, 'Thank you. To summarize: decouple localization from species ID, match specialist classifiers to camera-trap vs. aerial viewpoints, and confirm ablations cleanly on MoLab GPU before deployment. Questions welcome.')

    prs.save(str(OUT_PPTX))
    print(f'Saved {OUT_PPTX} ({OUT_PPTX.stat().st_size} bytes, {len(prs.slides)} slides)')


if __name__ == '__main__':
    build()
