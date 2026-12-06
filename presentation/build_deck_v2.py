"""Build the 10-slide art-directed evaluation deck as an editable 16:9 PowerPoint.

Mirrors the Slides artifact deck one-for-one: same copy, same geometry, same palette,
plus staggered entrance animations and the speaker notes.

Run:  uv run --with python-pptx python presentation/build_deck_v2.py
"""
from copy import deepcopy
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
IMG = HERE / 'assets' / 'deck_v2'
OUT = HERE / 'wildlife_recognition_stress_test_deck.pptx'

# ---------------------------------------------------------------- design system
INK = RGBColor(0x0D, 0x14, 0x11)
CARD = RGBColor(0x16, 0x21, 0x1C)
BONE = RGBColor(0xF1, 0xEE, 0xE4)
MUTE = RGBColor(0xA7, 0xB4, 0xAC)
DIM = RGBColor(0x84, 0x91, 0x8A)
AMBER = RGBColor(0xF2, 0xA5, 0x41)
TEAL = RGBColor(0x4F, 0xC1, 0xB8)
HAIR = RGBColor(0x28, 0x33, 0x2D)
TEAL_DK = RGBColor(0x23, 0x3B, 0x38)

HEAD = 'Space Grotesk'          # falls back to the system UI face if absent
BODY = 'Inter'
MONO = 'Consolas'
# Space Grotesk / Inter are not installed on most Windows machines; these are the
# substitutes PowerPoint will actually render with.
HEAD = 'Segoe UI Semibold'
BODY = 'Segoe UI'

PX = 144.0          # 1920 px canvas across 13.333 in
PAD = 128           # slide margin in px


def I(px):
    return Inches(px / PX)


def P(px):
    """HTML px -> points (144 px/in, 72 pt/in)."""
    return Pt(px / 2.0)


# ---------------------------------------------------------------- primitives
NS_P = 'http://schemas.openxmlformats.org/presentationml/2006/main'


def new_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.3333)
    prs.slide_height = Inches(7.5)
    return prs


def add_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = INK
    return slide


def rect(slide, x, y, w, h, fill=None, line=None, line_px=2, radius=None):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, I(x), I(y), I(w), I(h))
    if radius:
        shp.adjustments[0] = min(0.5, radius / min(w, h))
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_px / 2.0)
    shp.shadow.inherit = False
    return shp


def dashed(shp):
    ln = shp.line._get_or_add_ln()
    for tag in ('a:prstDash',):
        for el in ln.findall('{http://schemas.openxmlformats.org/drawingml/2006/main}prstDash'):
            ln.remove(el)
    d = etree.SubElement(ln, '{http://schemas.openxmlformats.org/drawingml/2006/main}prstDash')
    d.set('val', 'dash')
    return shp


def text(slide, x, y, w, text_, size=24, color=BONE, bold=False, font=BODY,
         align=PP_ALIGN.LEFT, h=None, lh=1.3, space=0, caps=False, nowrap=False):
    h = h if h is not None else size * lh + 8
    tb = slide.shapes.add_textbox(I(x), I(y), I(w), I(h))
    tf = tb.text_frame
    tf.word_wrap = not nowrap
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    lines = text_.split('\n')
    for i, line in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.line_spacing = lh
        run = para.add_run()
        run.text = line.upper() if caps else line
        f = run.font
        f.name = font
        f.size = P(size)
        f.bold = bold
        f.color.rgb = color
        if space:
            f._rPr.set('spc', str(int(space * 50)))
    return tb


def rich(slide, x, y, w, parts, size=24, font=BODY, lh=1.3, h=None, align=PP_ALIGN.LEFT):
    """parts = [(text, color, bold), ...] on one line."""
    h = h if h is not None else size * lh + 8
    tb = slide.shapes.add_textbox(I(x), I(y), I(w), I(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    para = tf.paragraphs[0]
    para.alignment = align
    para.line_spacing = lh
    for t, c, b in parts:
        run = para.add_run()
        run.text = t
        run.font.name = font
        run.font.size = P(size)
        run.font.bold = b
        run.font.color.rgb = c
    return tb


def line(slide, x, y, w, color=HAIR, px=2):
    return rect(slide, x, y, w, px, fill=color)


def arrow(slide, x1, y1, x2, y2, color=DIM, px=2):
    con = slide.shapes.add_connector(2, I(x1), I(y1), I(x2), I(y2))  # straight
    con.line.color.rgb = color
    con.line.width = Pt(px / 2.0)
    ln = con.line._get_or_add_ln()
    tail = etree.SubElement(ln, '{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd')
    tail.set('type', 'triangle')
    tail.set('w', 'sm')
    tail.set('h', 'sm')
    return con


def picture(slide, x, y, w, h, name):
    path = IMG / name
    pic = slide.shapes.add_picture(str(path), I(x), I(y), I(w), I(h))
    # centre-crop to the requested box
    iw, ih = pic.image.size
    box = (w / h)
    src = (iw / ih)
    if src > box:
        over = (1 - box / src) / 2
        pic.crop_left = pic.crop_right = over
    else:
        over = (1 - src / box) / 2
        pic.crop_top = pic.crop_bottom = over
    return pic


def notes(slide, body):
    slide.notes_slide.notes_text_frame.text = body


def footer(slide, label='Wildlife Recognition Stress Test'):
    text(slide, PAD, 976, 900, label, size=24, color=DIM, font=MONO, space=1)
    return None


def page_no(slide, n):
    text(slide, 1792 - 120, 976, 120, f'{n:02d}', size=24, color=DIM, font=MONO,
         align=PP_ALIGN.RIGHT)


def head(slide, eyebrow, title, teal=True, y=128, gap=16):
    e = text(slide, PAD, y, 1664, eyebrow, size=24, color=TEAL if teal else AMBER,
             font=MONO, caps=True, space=3)
    t = text(slide, PAD, y + 24 + gap + 8, 1664, title, size=64, color=BONE,
             bold=True, font=HEAD, lh=1.1)
    return e, t


# ---------------------------------------------------------------- animation
def animate(slide, steps):
    """steps = [(shape, delay_ms, 'fade'|'up'|'left'|'pop'), ...] auto-building."""
    if not steps:
        return
    uid = [3]

    def nid():
        uid[0] += 1
        return uid[0]

    def behavior_target(parent, shape, dur, extra=None):
        cb = etree.SubElement(parent, f'{{{NS_P}}}cBhvr')
        c = etree.SubElement(cb, f'{{{NS_P}}}cTn')
        c.set('id', str(nid()))
        c.set('dur', str(dur))
        if extra:
            for k, v in extra.items():
                c.set(k, v)
        tgt = etree.SubElement(cb, f'{{{NS_P}}}tgtEl')
        etree.SubElement(tgt, f'{{{NS_P}}}spTgt').set('spid', str(shape.shape_id))
        return cb

    def motion_par(shape, delay, opt):
        """opt = (path, dur_ms). Smooth travel along a layout-relative path."""
        path, dur = opt
        par = etree.Element(f'{{{NS_P}}}par')
        ctn = etree.SubElement(par, f'{{{NS_P}}}cTn')
        ctn.set('id', str(nid()))
        ctn.set('presetID', '0')
        ctn.set('presetClass', 'path')
        ctn.set('presetSubtype', '0')
        ctn.set('fill', 'hold')
        ctn.set('grpId', '0')
        ctn.set('nodeType', 'withEffect')
        st = etree.SubElement(ctn, f'{{{NS_P}}}stCondLst')
        etree.SubElement(st, f'{{{NS_P}}}cond').set('delay', str(int(delay)))
        kids = etree.SubElement(ctn, f'{{{NS_P}}}childTnLst')
        am = etree.SubElement(kids, f'{{{NS_P}}}animMotion')
        am.set('origin', 'layout')
        am.set('path', path)
        am.set('pathEditMode', 'relative')
        cb = behavior_target(am, shape, dur, {'fill': 'hold'})
        anl = etree.SubElement(cb, f'{{{NS_P}}}attrNameLst')
        etree.SubElement(anl, f'{{{NS_P}}}attrName').text = 'ppt_x'
        etree.SubElement(anl, f'{{{NS_P}}}attrName').text = 'ppt_y'
        return par

    def exit_par(shape, delay, dur=400):
        par = etree.Element(f'{{{NS_P}}}par')
        ctn = etree.SubElement(par, f'{{{NS_P}}}cTn')
        ctn.set('id', str(nid()))
        ctn.set('presetID', '10')
        ctn.set('presetClass', 'exit')
        ctn.set('presetSubtype', '0')
        ctn.set('fill', 'hold')
        ctn.set('grpId', '0')
        ctn.set('nodeType', 'withEffect')
        st = etree.SubElement(ctn, f'{{{NS_P}}}stCondLst')
        etree.SubElement(st, f'{{{NS_P}}}cond').set('delay', str(int(delay)))
        kids = etree.SubElement(ctn, f'{{{NS_P}}}childTnLst')
        ae = etree.SubElement(kids, f'{{{NS_P}}}animEffect')
        ae.set('transition', 'out')
        ae.set('filter', 'fade')
        behavior_target(ae, shape, dur)
        setel = etree.SubElement(kids, f'{{{NS_P}}}set')
        cb = behavior_target(setel, shape, 1, {'fill': 'hold'})
        anl = etree.SubElement(cb, f'{{{NS_P}}}attrNameLst')
        etree.SubElement(anl, f'{{{NS_P}}}attrName').text = 'style.visibility'
        to = etree.SubElement(setel, f'{{{NS_P}}}to')
        etree.SubElement(to, f'{{{NS_P}}}strVal').set('val', 'hidden')
        return par

    def pulse_par(shape, delay, opt=None):
        """One gentle grow-and-settle to draw the eye to a hero metric."""
        by = opt or 112000
        par = etree.Element(f'{{{NS_P}}}par')
        ctn = etree.SubElement(par, f'{{{NS_P}}}cTn')
        ctn.set('id', str(nid()))
        ctn.set('presetID', '6')
        ctn.set('presetClass', 'emph')
        ctn.set('presetSubtype', '0')
        ctn.set('fill', 'hold')
        ctn.set('grpId', '0')
        ctn.set('nodeType', 'withEffect')
        st = etree.SubElement(ctn, f'{{{NS_P}}}stCondLst')
        etree.SubElement(st, f'{{{NS_P}}}cond').set('delay', str(int(delay)))
        kids = etree.SubElement(ctn, f'{{{NS_P}}}childTnLst')
        sc = etree.SubElement(kids, f'{{{NS_P}}}animScale')
        behavior_target(sc, shape, 320, {'autoRev': '1'})
        byel = etree.SubElement(sc, f'{{{NS_P}}}by')
        byel.set('x', str(by))
        byel.set('y', str(by))
        return par

    def effect(shape, delay, kind, dur_override=None):
        if kind == 'motion':
            return motion_par(shape, delay, dur_override)
        if kind == 'exit':
            return exit_par(shape, delay, dur_override or 400)
        if kind == 'pulse':
            return pulse_par(shape, delay, dur_override)
        preset = {'fade': '10', 'up': '22', 'left': '22', 'pop': '10'}[kind]
        subtype = {'fade': '0', 'up': '1', 'left': '2', 'pop': '0'}[kind]
        filt = {'fade': 'fade', 'up': 'wipe(up)', 'left': 'wipe(left)', 'pop': 'fade'}[kind]
        dur = dur_override or {'fade': 500, 'up': 650, 'left': 650, 'pop': 400}[kind]
        par = etree.Element(f'{{{NS_P}}}par')
        ctn = etree.SubElement(par, f'{{{NS_P}}}cTn')
        ctn.set('id', str(nid()))
        ctn.set('presetID', preset)
        ctn.set('presetClass', 'entr')
        ctn.set('presetSubtype', subtype)
        ctn.set('fill', 'hold')
        ctn.set('grpId', '0')
        ctn.set('nodeType', 'withEffect')
        st = etree.SubElement(ctn, f'{{{NS_P}}}stCondLst')
        etree.SubElement(st, f'{{{NS_P}}}cond').set('delay', str(int(delay)))
        kids = etree.SubElement(ctn, f'{{{NS_P}}}childTnLst')

        setel = etree.SubElement(kids, f'{{{NS_P}}}set')
        cb = etree.SubElement(setel, f'{{{NS_P}}}cBhvr')
        c2 = etree.SubElement(cb, f'{{{NS_P}}}cTn')
        c2.set('id', str(nid()))
        c2.set('dur', '1')
        c2.set('fill', 'hold')
        s2 = etree.SubElement(c2, f'{{{NS_P}}}stCondLst')
        etree.SubElement(s2, f'{{{NS_P}}}cond').set('delay', '0')
        tgt = etree.SubElement(cb, f'{{{NS_P}}}tgtEl')
        etree.SubElement(tgt, f'{{{NS_P}}}spTgt').set('spid', str(shape.shape_id))
        anl = etree.SubElement(cb, f'{{{NS_P}}}attrNameLst')
        etree.SubElement(anl, f'{{{NS_P}}}attrName').text = 'style.visibility'
        to = etree.SubElement(setel, f'{{{NS_P}}}to')
        etree.SubElement(to, f'{{{NS_P}}}strVal').set('val', 'visible')

        ae = etree.SubElement(kids, f'{{{NS_P}}}animEffect')
        ae.set('transition', 'in')
        ae.set('filter', filt)
        cb2 = etree.SubElement(ae, f'{{{NS_P}}}cBhvr')
        c3 = etree.SubElement(cb2, f'{{{NS_P}}}cTn')
        c3.set('id', str(nid()))
        c3.set('dur', str(dur))
        tgt2 = etree.SubElement(cb2, f'{{{NS_P}}}tgtEl')
        etree.SubElement(tgt2, f'{{{NS_P}}}spTgt').set('spid', str(shape.shape_id))
        return par

    timing = etree.SubElement(slide._element, f'{{{NS_P}}}timing')
    tnlst = etree.SubElement(timing, f'{{{NS_P}}}tnLst')
    root_par = etree.SubElement(tnlst, f'{{{NS_P}}}par')
    root_ctn = etree.SubElement(root_par, f'{{{NS_P}}}cTn')
    root_ctn.set('id', '1')
    root_ctn.set('dur', 'indefinite')
    root_ctn.set('restart', 'never')
    root_ctn.set('nodeType', 'tmRoot')
    root_kids = etree.SubElement(root_ctn, f'{{{NS_P}}}childTnLst')
    seq = etree.SubElement(root_kids, f'{{{NS_P}}}seq')
    seq.set('concurrent', '1')
    seq.set('nextAc', 'seek')
    seq_ctn = etree.SubElement(seq, f'{{{NS_P}}}cTn')
    seq_ctn.set('id', '2')
    seq_ctn.set('dur', 'indefinite')
    seq_ctn.set('nodeType', 'mainSeq')
    seq_kids = etree.SubElement(seq_ctn, f'{{{NS_P}}}childTnLst')

    grp = etree.SubElement(seq_kids, f'{{{NS_P}}}par')
    grp_ctn = etree.SubElement(grp, f'{{{NS_P}}}cTn')
    grp_ctn.set('id', '3')
    grp_ctn.set('fill', 'hold')
    gst = etree.SubElement(grp_ctn, f'{{{NS_P}}}stCondLst')
    etree.SubElement(gst, f'{{{NS_P}}}cond').set('delay', '0')
    grp_kids = etree.SubElement(grp_ctn, f'{{{NS_P}}}childTnLst')
    for step in steps:
        shape, delay, kind = step[0], step[1], step[2]
        dur_override = step[3] if len(step) > 3 else None
        # each effect needs its own wrapper level, or PowerPoint splits the
        # visibility "set" and the animation into two entries in the pane
        wrap = etree.SubElement(grp_kids, f'{{{NS_P}}}par')
        wctn = etree.SubElement(wrap, f'{{{NS_P}}}cTn')
        wctn.set('id', str(nid()))
        wctn.set('fill', 'hold')
        wst = etree.SubElement(wctn, f'{{{NS_P}}}stCondLst')
        etree.SubElement(wst, f'{{{NS_P}}}cond').set('delay', '0')
        wkids = etree.SubElement(wctn, f'{{{NS_P}}}childTnLst')
        wkids.append(effect(shape, delay, kind, dur_override))

    for tag, evt in (('prevCondLst', 'onPrev'), ('nextCondLst', 'onNext')):
        cl = etree.SubElement(seq, f'{{{NS_P}}}{tag}')
        cond = etree.SubElement(cl, f'{{{NS_P}}}cond')
        cond.set('evt', evt)
        cond.set('delay', '0')
        tgt = etree.SubElement(cond, f'{{{NS_P}}}tgtEl')
        etree.SubElement(tgt, f'{{{NS_P}}}sldTgt')


def stagger(shapes, start=0, step=120, kind='fade'):
    return [(s, start + i * step, kind) for i, s in enumerate(shapes)]


def packet(slide, cx, cy, color, d=22):
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, I(cx - d / 2), I(cy - d / 2), I(d), I(d))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.color.rgb = INK
    shp.line.width = Pt(1)
    shp.shadow.inherit = False
    return shp


def flow(slide, cx, cy, dx_px, dy_px, color, appear, travel=1600, steps_out=None, d=22):
    """A data packet that fades in, travels dx/dy px, then fades out.

    Returns the list of animation steps; append it to the slide's step list so the
    packet reads as data moving through the pipeline rather than decoration.
    """
    pk = packet(slide, cx, cy, color, d)
    path = f'M 0 0 L {dx_px / 1920.0:.4f} {dy_px / 1080.0:.4f} E'
    seq = [(pk, appear, 'fade', 300),
           (pk, appear + 300, 'motion', (path, travel)),
           (pk, appear + 300 + travel, 'exit', 300)]
    return seq


def transition(slide, kind='fade', spd='med'):
    el = etree.SubElement(slide._element, f'{{{NS_P}}}transition')
    el.set('spd', spd)
    etree.SubElement(el, f'{{{NS_P}}}{kind}')
    return el


# ================================================================ slides
def slide_cover(prs):
    s = add_slide(prs)
    a = []
    # viewfinder, top right
    vx, vy = 1104, 88
    for cx, cy, w, h in ((0, 0, 60, 4), (0, 0, 4, 60), (500, 0, 60, 4), (556, 0, 4, 60),
                         (500, 516, 60, 4), (556, 456, 4, 60), (0, 516, 60, 4), (0, 456, 4, 60)):
        rect(s, vx + cx, vy + cy, w, h, fill=RGBColor(0x5A, 0x63, 0x5D))
    g1 = text(s, vx + 60, vy + 80, 400, 'full-frame guess', size=24, color=AMBER, font=MONO)
    g2 = dashed(rect(s, vx + 60, vy + 120, 380, 200, fill=None, line=AMBER, line_px=3, radius=6))
    g3 = rect(s, vx + 140, vy + 170, 220, 110, fill=None, line=TEAL, line_px=4, radius=4)
    g4 = text(s, vx + 60, vy + 340, 460, 'detect → crop → classify', size=24,
              color=TEAL, font=MONO)
    a += [(g1, 900, 'fade'), (g2, 1100, 'fade'), (g3, 1500, 'pop'), (g4, 1800, 'fade')]

    e = text(s, PAD, 128, 1000, 'Computer vision · final project evaluation',
             size=24, color=AMBER, font=MONO, caps=True, space=3)
    t = text(s, PAD, 180, 1000, 'Wildlife\nRecognition\nStress Test', size=112,
             color=BONE, bold=True, font=HEAD, lh=1.04)
    l = text(s, PAD, 596, 980, 'Repairing a vision-language camera-trap pipeline under '
             'night IR, camouflage, occlusion, empty triggers and drone views.',
             size=32, color=MUTE, lh=1.35)
    b = text(s, PAD, 700, 900, 'Saif Shahzad · Shahoud Shahid', size=28, color=DIM, font=MONO)
    a += [(e, 0, 'fade'), (t, 150, 'fade'), (l, 450, 'fade'), (b, 650, 'fade')]

    kpis = [(0, '43.3%', 'strict species accuracy on held-out clips, up from 19.4%'),
            (570, '10.7×', 'faster: 2.32 s per clip instead of 24.74 s'),
            (1140, '218 + 130', 'held-out clips, plus a separate public confirmatory set')]
    for i, (dx, n, lab) in enumerate(kpis):
        line(s, PAD + dx, 800, 524)
        k1 = text(s, PAD + dx, 826, 524, n, size=64, color=TEAL if i < 2 else BONE,
                  bold=True, font=HEAD)
        k2 = text(s, PAD + dx, 906, 500, lab, size=24, color=MUTE, lh=1.3)
        a += [(k1, 1000 + i * 180, 'fade'), (k2, 1080 + i * 180, 'fade')]

    notes(s, 'Opening. We took a published wildlife-recognition method - Real-Wild-VLM, which '
          'prompts a 7-billion-parameter vision-language model on camera-trap video - rebuilt it '
          'faithfully, and stress-tested it on footage that looks like real fieldwork: night '
          'infrared, camouflage, occlusion, empty trigger bursts and drone views. Then we '
          'diagnosed where it breaks and built a detector-first alternative. The three numbers: '
          'strict species accuracy rises from 19.4% to 43.3% on 134 species-level held-out clips; '
          'mean latency drops from 24.74 to 2.32 seconds per clip; and every ablation was re-run '
          'on a separate 130-clip public set. Scope of the claim: we beat our faithful '
          're-implementation on our stress set, not the paper’s published numbers.')
    transition(s)
    animate(s, a)


def slide_hazards(prs):
    s = add_slide(prs)
    a = []
    e, t = head(s, 'Problem overview', 'Field video breaks recognition in five ways', teal=False)
    a += [(e, 0, 'fade'), (t, 120, 'fade')]
    tiles = [('imp_empty_blob.png', '01', 'Empty trigger', 'No animal in frame, yet the VLM answered “cat”'),
             ('reg_skunk.png', '02', 'Night infrared', 'Monochrome frames erase colour and pelage cues'),
             ('fa_blur_miss.png', '03', 'Motion blur', 'A smeared tail: the single-pass detector found nothing'),
             ('fa_ir_mislabel.png', '04', 'Low light, clutter', 'Small body on leaf litter: wrong species'),
             ('reg_zebra.png', '05', 'Aerial herd', '18 zebras from above; the baseline counted 10')]
    tw, gap = 304, 36
    for i, (img, n, k, d) in enumerate(tiles):
        x = PAD + i * (tw + gap)
        p = picture(s, x, 300, tw, 260, img)
        n1 = text(s, x, 580, tw, n, size=24, color=DIM, font=MONO)
        k1 = text(s, x, 614, tw, k, size=28, color=BONE, bold=True, font=HEAD)
        d1 = text(s, x, 654, tw, d, size=24, color=MUTE, lh=1.3)
        a += [(p, 250 + i * 130, 'fade'), (n1, 300 + i * 130, 'fade'),
              (k1, 300 + i * 130, 'fade'), (d1, 340 + i * 130, 'fade')]
    line(s, PAD, 796, 1664)
    stats = [('312', 'benchmark clips', BONE), ('120', 'SA-FARI camera-trap clips', BONE),
             ('120', 'seeded stress variants', AMBER), ('50', 'empty Caltech bursts', BONE),
             ('22', 'KABR drone clips', BONE), ('94 / 218', 'dev / held-out test', BONE)]
    sw = 1664 / 6
    for i, (n, lab, c) in enumerate(stats):
        x = PAD + i * sw
        s1 = text(s, x, 826, sw - 24, n, size=40, color=c, bold=True, font=HEAD)
        s2 = text(s, x, 876, sw - 24, lab, size=24, color=MUTE, lh=1.25)
        a += [(s1, 1000 + i * 90, 'fade'), (s2, 1040 + i * 90, 'fade')]
    footer(s)
    page_no(s, 2)
    notes(s, 'All five frames are real clips from our benchmark, not illustrations. 1: a Caltech '
          'empty burst - the plain Qwen prompt named a cat. 2: infrared night footage, where '
          'colour cues disappear. 3: a motion-blurred SA-FARI stress variant on which '
          'MegaDetector found no animal. 4: a darkened forest-floor clip in the baseline’s '
          'species-mismatch bucket. 5: a KABR drone clip with 18 Grevy’s zebra; the baseline '
          'counted 10. Each hazard hits a different stage: rejecting empties, recognising '
          'species, detecting, and counting. The strip below is the benchmark we built: 312 clips '
          '- 120 SA-FARI camera-trap clips across day, night, camouflage and occlusion; 120 '
          'seeded stress variants (low light, motion blur, 4x downscale, occlusion box); 50 '
          'genuinely empty Caltech bursts; and 22 KABR drone clips. Splits are grouped by source '
          'clip and camera: 94 dev clips for every tuning decision, 218 held out for reporting.')
    transition(s)
    animate(s, a)


def slide_baseline(prs):
    s = add_slide(prs)
    a = []
    e, t = head(s, 'Baseline · Real-Wild-VLM + SA-FARI, rebuilt',
                'A VLM names it, a tracker counts it', teal=False)
    a += [(e, 0, 'fade'), (t, 120, 'fade')]
    top = 300
    node = rect(s, PAD, top + 40, 240, 480, fill=CARD, line=HAIR, radius=14)
    n1 = text(s, PAD + 32, top + 80, 180, 'Video clip', size=28, color=BONE, bold=True, font=HEAD)
    n2 = text(s, PAD + 32, top + 124, 180, 'camera trap or drone, .mp4', size=24, color=MUTE, lh=1.3)
    a += [(node, 200, 'fade'), (n1, 240, 'fade'), (n2, 280, 'fade')]

    # (x, w, title, title_dy_for_body, body lines, mono?, outline colour)
    lanes = [(top, 'Recognition · Real-Wild-VLM', AMBER,
              [(352, 320, '10 segment-centre\nframes', 84, 'long side 768 px', False, None),
               (784, 360, 'Qwen2.5-VL-7B', 48, '4-bit, greedy decoding\nplain · p1 · p2', False, AMBER),
               (1256, 408, 'Label | High / Low', 48,
                '18.6% exact labels\n24.74 s per clip', True, 'out')]),
             (top + 280, 'Counting · SA-FARI style', DIM,
              [(352, 320, '15 uniform frames', 48, 'cached detections', False, None),
               (784, 360, 'MegaDetectorV6\n+ ByteTrack', 84, 'boxes kept at conf ≥ 0.25', False, None),
               (1256, 408, 'Animal count', 48,
                '1.22 mean abs. error\ntrack count per clip', True, 'out')])]
    for li, (ly, lane_label, lane_col, items) in enumerate(lanes):
        ll = text(s, PAD + 352, ly - 4, 792, lane_label, size=24, color=lane_col,
                  font=MONO, caps=True, space=2)
        a.append((ll, 300 + li * 120, 'fade'))
        for ii, (lx, lw, title, body_dy, body, mono, border) in enumerate(items):
            out = border == 'out'
            bx = rect(s, PAD + lx, ly + 40, lw, 200, fill=None if out else CARD,
                      line=AMBER if border is AMBER else (DIM if out else HAIR), radius=12)
            if out:
                dashed(bx)
            t1 = text(s, PAD + lx + 32, ly + 72, lw - 64, title, size=28, color=BONE,
                      bold=True, font=HEAD, lh=1.2)
            t2 = text(s, PAD + lx + 32, ly + 72 + body_dy, lw - 64, body, size=24,
                      color=AMBER if out else MUTE, font=MONO if mono else BODY, lh=1.4)
            d = 400 + ii * 150 + li * 60
            a += [(bx, d, 'fade'), (t1, d + 40, 'fade'), (t2, d + 70, 'fade')]
            if ii:
                arrow(s, PAD + lx - 112, ly + 140, PAD + lx - 8, ly + 140,
                      color=AMBER if out and li == 0 else DIM)
        arrow(s, PAD + 240, ly + 140, PAD + 344, ly + 140, color=DIM)
    # one data packet flows down each lane, so the two parallel paths read as motion
    a += flow(s, 392, top + 140, 1196, 0, AMBER, 950, travel=1500)
    a += flow(s, 392, top + 420, 1196, 0, TEAL, 1150, travel=1500)
    sl = text(s, PAD, 900, 1664, 'Claim scope: we beat our faithful rebuild on our stress set, '
              'not the paper’s published scores. Every threshold set on dev only.',
              size=24, color=DIM, lh=1.3)
    a.append((sl, 1400, 'fade'))
    footer(s)
    page_no(s, 3)
    notes(s, 'The baseline follows Real-Wild-VLM as closely as the paper allows. Recognition: ten '
          'frames at segment centres, long side 768 pixels, sent to Qwen2.5-VL-7B with one of '
          'three prompts - plain forced choice, p1 which allows EMPTY, and p2 which adds '
          'morphology cues derived only from dev-split errors. Output is a label plus High or Low '
          'confidence, parsed against our 51-label list; unparseable answers are kept and '
          'flagged, never dropped. Counting is the SA-FARI recipe: MegaDetectorV6 on 15 frames, '
          'ByteTrack, boxes at confidence 0.25 or higher. Deviations are documented: 4-bit MLX '
          'weights, greedy 48-token decoding, reconstructed wording where the paper elides it. '
          'Results on the 218 held-out clips: 18.6% exact label accuracy, 0.0 empty F1, count '
          'error 1.22, and 24.74 seconds per clip.')
    transition(s)
    animate(s, a)


def slide_failures(prs):
    s = add_slide(prs)
    a = []
    e, t = head(s, 'Limitations · where and why the papers fail',
                'Each stage breaks on a different hazard', teal=False)
    a += [(e, 0, 'fade'), (t, 120, 'fade')]
    stages = ['Detect', 'Reject empties', 'Recognise', 'Count']
    rail_y = 332
    line(s, PAD + 196, rail_y + 72, 1272, color=RGBColor(0x30, 0x3A, 0x35))
    cards = [('SA-FARI detector', '10.7%', 'of stress clips: no animal detected at all',
              'One full-frame pass misses blurred, dark or tiny bodies'),
             ('Real-Wild-VLM', '35 / 35', 'empty clips were given a species',
              'The plain prompt cannot say EMPTY; p1 can, but rejects 74.7% of real animals'),
             ('Real-Wild-VLM', '1 / 21', 'clean daytime clips named correctly',
              'A small animal in a cluttered 768 px frame: 25 clips collapse to “squirrel”'),
             ('SA-FARI tracker', '4.53', 'count error on drone herds, against 1.22 overall',
              'Distant herd members are missed and tracks fragment')]
    cw, gap = 392, 32
    for i, (tag, num, desc, why) in enumerate(cards):
        x = PAD + i * (cw + gap)
        st = text(s, x, rail_y, cw, stages[i], size=24, color=BONE, font=MONO,
                  caps=True, space=2, align=PP_ALIGN.CENTER)
        dot = rect(s, x + cw / 2 - 14, rail_y + 58, 28, 28, fill=AMBER, radius=14)
        bx = rect(s, x, 436, cw, 388, fill=CARD, line=RGBColor(0x3A, 0x33, 0x24), radius=12)
        c1 = text(s, x + 28, 464, cw - 56, tag, size=24, color=DIM, font=MONO)
        c2 = text(s, x + 28, 500, cw - 56, num, size=56, color=AMBER, bold=True, font=HEAD)
        c3 = text(s, x + 28, 572, cw - 56, desc, size=24, color=BONE, lh=1.3)
        c4 = text(s, x + 28, 652, cw - 56, 'Why', size=24, color=AMBER, font=MONO)
        c5 = text(s, x + 28, 686, cw - 56, why, size=24, color=MUTE, lh=1.3)
        a += [(st, 200 + i * 60, 'fade'), (dot, 260 + i * 60, 'pop'), (bx, 400 + i * 150, 'fade'),
              (c1, 440 + i * 150, 'fade'), (c2, 480 + i * 150, 'pop'),
              (c3, 520 + i * 150, 'fade'), (c4, 560 + i * 150, 'fade'), (c5, 580 + i * 150, 'fade')]
    bl = text(s, PAD, 866, 1664, 'Common root: one model must find, reject and name animals in '
              'the whole frame, with no multi-frame check.', size=28, color=MUTE)
    a.append((bl, 1150, 'fade'))
    footer(s)
    page_no(s, 4)
    notes(s, 'This slide answers where and why the two source methods underperform, on the 218 '
          'held-out clips. Detect: on stress variants MegaDetector finds nothing in 10.7% of '
          'clips, because a single full-frame pass loses blurred, dark or tiny bodies. Reject '
          'empties: the plain prompt’s output grammar has no EMPTY, so it named a species on '
          'all 35 empty bursts. The paper’s rejection prompt p1 fixes empties but on dev '
          'called 74.7% of real animal clips EMPTY, and p2 58.2% - a trade-off, not a fix. '
          'Recognise: only 1 of 21 clean daytime clips was right; small mammals against dense '
          'forest collapse to “squirrel”. Count: drone herds of up to 21 animals give a '
          'count error of 4.53, with 9 of 15 undercounted. The common root: one model does '
          'finding, rejecting and naming on the whole frame, with no evidence pooled across frames.')
    transition(s)
    animate(s, a)


def slide_pipeline(prs):
    s = add_slide(prs)
    a = []
    e, t = head(s, 'Proposed modifications · detector-first',
                'Find the animal first, then ask a specialist')
    a += [(e, 0, 'fade'), (t, 120, 'fade')]
    y0 = 364
    nodes = [(0, 'Sample', '15 frames per clip', False),
             (285, 'Detect', 'MegaDetectorV6 animal boxes', True),
             (570, 'Gate empties', 'multi-frame support; static boxes dropped', True),
             (854, 'Track', 'ByteTrack, one track per animal', True),
             (1139, 'Crop', '5 sharpest tight crops per track', True),
             (1424, 'Classify', 'SpeciesNet v4.0.3a on crops', True)]
    chips = [(285, 'opt · SAHI'), (854, 'opt · merge'),
             (1139, 'opt · CLAHE'), (1424, 'opt · router')]
    for i, (x, label) in enumerate(chips):
        c = dashed(rect(s, PAD + x, y0 - 100, 240, 72, fill=None, line=RGBColor(0x3C, 0x47, 0x41), radius=8))
        ct = text(s, PAD + x, y0 - 78, 240, label, size=24, color=DIM, font=MONO, align=PP_ALIGN.CENTER)
        a += [(c, 1100 + i * 90, 'fade'), (ct, 1130 + i * 90, 'fade')]
    for i, (x, title, sub, ok) in enumerate(nodes):
        bx = rect(s, PAD + x, y0, 240, 176, fill=CARD, line=TEAL if ok else HAIR, radius=12)
        t1 = text(s, PAD + x + 24, y0 + 24, 196, title, size=28, color=BONE, bold=True, font=HEAD)
        t2 = text(s, PAD + x + 24, y0 + 68, 196, sub, size=24, color=MUTE, lh=1.3)
        a += [(bx, 200 + i * 130, 'fade'), (t1, 240 + i * 130, 'fade'), (t2, 270 + i * 130, 'fade')]
        if i:
            arrow(s, PAD + x - 45, y0 + 88, PAD + x - 6, y0 + 88, color=TEAL)
    eb = dashed(rect(s, PAD + 570, y0 + 236, 240, 140, fill=None, line=DIM, radius=12))
    e1 = text(s, PAD + 594, y0 + 262, 196, 'EMPTY', size=28, color=BONE, bold=True, font=HEAD)
    e2 = text(s, PAD + 594, y0 + 304, 196, 'exits early, no classifier', size=24, color=MUTE, lh=1.3)
    ob = dashed(rect(s, PAD + 1139, y0 + 236, 525, 140, fill=None, line=TEAL, radius=12))
    o1 = text(s, PAD + 1163, y0 + 262, 480, 'Species · count · empty flag', size=28,
              color=BONE, bold=True, font=HEAD)
    o2 = text(s, PAD + 1163, y0 + 304, 480, 'count = most animals in one frame', size=24, color=MUTE)
    arrow(s, PAD + 690, y0 + 180, PAD + 690, y0 + 232, color=DIM)
    arrow(s, PAD + 1544, y0 + 180, PAD + 1544, y0 + 232, color=TEAL)
    a += [(eb, 700, 'fade'), (e1, 740, 'fade'), (e2, 770, 'fade'),
          (ob, 950, 'fade'), (o1, 990, 'fade'), (o2, 1020, 'fade')]
    # the detector-first story in motion: the animal packet runs the whole row,
    # while an empty clip splits off at the gate and exits before any classifier.
    # rest positions sit on the connector gaps, so static views read them as flow markers.
    a += flow(s, 388, y0 + 88, 1284, 0, TEAL, 1150, travel=1900)
    a += flow(s, 818, y0 + 206, 0, 100, DIM, 2050, travel=650)
    fixes = [('Clutter → “squirrel”', 'crop every track; SpeciesNet names it'),
             ('Empty clips named', 'gate needs multi-frame support, exits early'),
             ('Missed, dark animals', 'SAHI tiles and IR CLAHE, as flags'),
             ('Drone views, split tracks', 'view router and track merging, as flags')]
    fw = 1664 / 4
    for i, (f, fx) in enumerate(fixes):
        x = PAD + i * fw
        line(s, x, 800, fw - 32, color=TEAL_DK)
        f1 = text(s, x, 824, fw - 32, f, size=24, color=AMBER, bold=True)
        f2 = text(s, x, 858, fw - 32, fx, size=24, color=BONE, lh=1.3)
        a += [(f1, 1500 + i * 110, 'fade'), (f2, 1530 + i * 110, 'fade')]
    footer(s)
    page_no(s, 5)
    notes(s, 'Our modification separates the jobs the baseline forced into one model. '
          'MegaDetectorV6 finds animals on 15 frames. The temporal gate then decides emptiness: a '
          'clip needs a box at 0.65 or more, or two frames at 0.40 or more, and boxes that stay '
          'still across three or more frames with IoU of 0.92 or more are dropped as rocks or '
          'shadows. Empty clips exit there with no classifier call. Animal clips continue: '
          'ByteTrack builds tracks, we keep the five sharpest tight crops per track, and Google '
          'SpeciesNet names them; the count is the most animals visible in one frame. The bottom '
          'strip maps each limitation from the previous slide to its fix. The four dashed chips '
          'are optional modules aimed at the remaining failures - SAHI tiling and infrared CLAHE '
          'for missed or dark animals, a label-free BioCLIP viewpoint router for drone footage, '
          'and track merging for occlusion. All are toggleable flags, and the ablation decides '
          'which ones stay.')
    transition(s)
    animate(s, a)


def slide_results(prs):
    s = add_slide(prs)
    a = []
    e, t = head(s, 'Results · baseline vs. improved, 218 held-out clips',
                'Twice the accuracy at a tenth of the time')
    a += [(e, 0, 'fade'), (t, 120, 'fade')]
    py = 300
    # accuracy panel
    p1 = rect(s, PAD, py, 560, 480, fill=CARD, line=HAIR, radius=16)
    a.append((p1, 200, 'fade'))
    d1 = text(s, PAD + 32, py + 20, 400, '2×', size=88, color=TEAL, bold=True, font=HEAD)
    c1 = text(s, PAD + 32, py + 132, 480, 'exact labels · 183 animal clips', size=24,
              color=DIM, font=MONO)
    line(s, PAD + 40, py + 430, 480, color=RGBColor(0x3A, 0x45, 0x3F))
    b1 = rect(s, PAD + 96, py + 318, 160, 112, fill=AMBER)
    b2 = rect(s, PAD + 304, py + 207, 160, 223, fill=TEAL)
    v1 = text(s, PAD + 96, py + 278, 160, '18.6%', size=28, color=BONE, font=MONO, align=PP_ALIGN.CENTER)
    v2 = text(s, PAD + 304, py + 167, 160, '37.2%', size=28, color=BONE, font=MONO, align=PP_ALIGN.CENTER)
    l1 = text(s, PAD + 96, py + 442, 160, 'Qwen', size=24, color=AMBER, font=MONO, align=PP_ALIGN.CENTER)
    l2 = text(s, PAD + 304, py + 442, 160, 'ours', size=24, color=TEAL, font=MONO, align=PP_ALIGN.CENTER)
    a += [(b1, 400, 'up'), (b2, 550, 'up'), (v1, 900, 'fade'), (v2, 1000, 'fade'),
          (l1, 400, 'fade'), (l2, 550, 'fade'), (d1, 1200, 'pop'), (c1, 1250, 'fade')]
    # time race panel
    tx = PAD + 624
    p2 = rect(s, tx, py, 1040, 480, fill=CARD, line=HAIR, radius=16)
    a.append((p2, 300, 'fade'))
    k1 = text(s, tx + 40, py + 196, 600, 'Qwen 2.5-VL-7B, full frames', size=24, color=AMBER, font=MONO)
    rect(s, tx + 40, py + 236, 960, 48, fill=RGBColor(0x1E, 0x29, 0x23), radius=6)
    bar1 = rect(s, tx + 40, py + 236, 950, 48, fill=AMBER, radius=6)
    n1 = text(s, tx + 840, py + 190, 200, '24.74 s', size=32, color=BONE, bold=True, font=MONO,
              align=PP_ALIGN.RIGHT)
    k2 = text(s, tx + 40, py + 316, 600, 'ours, detector-first', size=24, color=TEAL, font=MONO)
    rect(s, tx + 40, py + 356, 960, 48, fill=RGBColor(0x1E, 0x29, 0x23), radius=6)
    bar2 = rect(s, tx + 40, py + 356, 89, 48, fill=TEAL, radius=6)
    n2 = text(s, tx + 149, py + 360, 200, '2.32 s', size=32, color=BONE, bold=True, font=MONO)
    text(s, tx + 40, py + 424, 100, '0 s', size=24, color=DIM, font=MONO)
    text(s, tx + 900, py + 424, 100, '25 s', size=24, color=DIM, font=MONO, align=PP_ALIGN.RIGHT)
    d2 = text(s, tx + 32, py + 20, 600, '10.7× faster', size=88, color=TEAL, bold=True, font=HEAD)
    c2 = text(s, tx + 32, py + 132, 700, 'mean seconds per clip, same 218 clips', size=24,
              color=DIM, font=MONO)
    a += [(k1, 600, 'fade'), (bar1, 800, 'left', 2474), (n1, 3350, 'fade'),
          (k2, 700, 'fade'), (bar2, 800, 'left', 232), (n2, 1100, 'fade'),
          (d2, 3550, 'pop'), (c2, 3650, 'fade'), (d2, 4000, 'pulse'), (d1, 1650, 'pulse')]
    line(s, PAD, 812, 1664)
    strip = [('0 → 36.4%', 'empty-clip F1, 35 empty bursts', TEAL, 0, 420),
             ('1.22 → 0.99', 'mean count error', TEAL, 480, 420),
             ('Crops alone don’t do it',
              'BioCLIP on crops 17.5%, context Qwen 14.2%: the specialist is the gain', BONE, 960, 704)]
    for i, (n, d, c, dx, w) in enumerate(strip):
        s1 = text(s, PAD + dx, 836, w, n, size=40, color=c, bold=True, font=HEAD)
        s2 = text(s, PAD + dx, 888, w, d, size=24, color=MUTE, lh=1.3)
        a += [(s1, 3900 + i * 150, 'fade'), (s2, 3950 + i * 150, 'fade')]
    footer(s)
    page_no(s, 6)
    notes(s, 'Same 218 held-out clips, baseline against our pipeline. Left: exact label accuracy '
          'on the 183 animal clips doubles, from 18.6% for Qwen on full frames to 37.2% for '
          'SpeciesNet on detector crops. Right, watch the two bars: they fill at the same rate, '
          'one tenth of real time. Ours is finished at 2.32 seconds a clip while Qwen is still '
          'working, all the way to 24.74 seconds: 10.7 times faster. Underneath: empty-clip F1 '
          'goes from zero - plain Qwen never says empty - to 36.4%, and mean count error drops '
          'from 1.22 to 0.99. And the control runs show where the gain comes from: BioCLIP on the '
          'same crops gets only 17.5%, and Qwen given crops plus scene context drops to 14.2%. '
          'Cropping alone isn’t enough; the specialist classifier is. Caveat: the SpeciesNet '
          'run reused this held-out split after other results had been seen, so these numbers are '
          'exploratory, which is why we built the separate public confirmatory set.')
    transition(s)
    animate(s, a)


def slide_stress(prs):
    s = add_slide(prs)
    a = []
    e, t = head(s, 'Results · strict species accuracy, held-out clips',
                'Gains survive damage, not altitude')
    a += [(e, 0, 'fade'), (t, 120, 'fade')]
    py = 300
    panels = [
        (0, False, '+21.0 pp', '95% CI 0.0 to +41.8', 'Clean clips', 'n = 62',
         [(56, 144, 97, '25.8', AMBER, 'Qwen'), (248, 144, 176, '46.8', TEAL, 'ours')]),
        (608, False, '+26.4 pp', '95% CI +9.7 to +44.4', 'Stressed', 'n = 72',
         [(56, 144, 52, '13.9', AMBER, 'Qwen'), (248, 144, 151, '40.3', TEAL, 'ours')]),
        (1216, True, '−26.7 pp', 'n = 15 · BioCLIP leads', 'From the air', 'drone',
         [(32, 112, 225, '60.0', AMBER, 'Qwen'), (168, 112, 125, '40.3x', TEAL, 'ours'),
          (304, 112, 275, '73.3', None, 'BioCLIP')]),
    ]
    panels[2][6][1] = (168, 112, 125, '33.3', TEAL, 'ours')
    base = 470
    for pi, (dx, neg, big, ci, name, sub, bars) in enumerate(panels):
        x = PAD + dx
        bx = rect(s, x, py, 448, 580, fill=CARD,
                  line=RGBColor(0x5A, 0x44, 0x24) if neg else HAIR, radius=16)
        a.append((bx, 200 + pi * 200, 'fade'))
        line(s, x + 24, py + base, 400, color=RGBColor(0x3A, 0x45, 0x3F))
        for bi, (bxx, bw, bh, val, col, lab) in enumerate(bars):
            if col is None:
                bar = dashed(rect(s, x + bxx, py + base - bh, bw, bh, fill=None, line=TEAL, line_px=3))
            else:
                bar = rect(s, x + bxx, py + base - bh, bw, bh, fill=col)
            v = text(s, x + bxx, py + base - bh - 40, bw, val, size=28, color=BONE,
                     font=MONO, align=PP_ALIGN.CENTER)
            l = text(s, x + bxx, py + base + 12, bw, lab, size=24,
                     color=AMBER if col is AMBER else TEAL, font=MONO, align=PP_ALIGN.CENTER)
            d = 400 + pi * 200 + bi * 150
            a += [(bar, d, 'up'), (v, d + 350, 'fade'), (l, d, 'fade')]
        bigt = text(s, x + 32, py + 20, 400, big, size=88, color=AMBER if neg else TEAL,
                    bold=True, font=HEAD)
        cit = text(s, x + 32, py + 132, 400, ci, size=24, color=DIM, font=MONO)
        nm = rich(s, x + 32, py + 524, 400,
                  [(name, BONE, True), ('   ' + sub, DIM, False)], size=32, font=HEAD)
        a += [(bigt, 900 + pi * 200, 'pop'), (cit, 960 + pi * 200, 'fade'),
              (nm, 500 + pi * 200, 'fade')]
    f1 = rich(s, PAD, 912, 1100, [('Combined, n = 134: +23.9 pp', BONE, True),
                                  ('  ·  95% CI +9.7 to +38.2', MUTE, False)], size=28)
    f2 = text(s, PAD + 1100, 912, 564, 'Small, camouflaged: 0 of 5 for both', size=28,
              color=AMBER, align=PP_ALIGN.RIGHT)
    a += [(f1, 1700, 'fade'), (f2, 1800, 'fade')]
    footer(s)
    page_no(s, 7)
    notes(s, 'Strict species accuracy counts only clips whose truth is a real species, 134 of the '
          '183 animal clips. Clean clips: Qwen 25.8%, our pipeline 46.8%, plus 21 points - but '
          'its paired 95% interval touches zero, so we don’t call that one significant on its '
          'own. Now the 72 stressed variants - low light, blur, downscaling and occlusion: Qwen '
          'collapses to 13.9% while we hold 40.3%. The gain grows to 26.4 points, with an '
          'interval of +9.7 to +44.4. Combined, it is 23.9 points, +9.7 to +38.2. Then the honest '
          'exception: from the air, SpeciesNet falls to 33.3% while Qwen gets 60.0% and BioCLIP, '
          'the dashed bar, 73.3%. A camera-trap specialist doesn’t transfer to top-down '
          'views; only 15 clips, so the interval is wide. And the five small or camouflaged clips '
          'stay unsolved: zero for both. Intervals use 1,000 paired resamples grouped by source clip.')
    transition(s)
    animate(s, a)


def slide_confirm(prs):
    s = add_slide(prs)
    a = []
    e, t = head(s, 'Results · 130 fresh public clips, RTX PRO 6000',
                'Confirmed: better on every axis')
    a += [(e, 0, 'fade'), (t, 120, 'fade')]
    lg = rich(s, PAD, 296, 1040, [('▬ Qwen, plain prompt (A0)', AMBER, False),
                                  ('     ▬ ours, default (A3b)', TEAL, False)],
              size=24, font=MONO)
    a.append((lg, 200, 'fade'))
    rows = [('Species accuracy', '↑', 470, '47.0%', 520, '52.0%', '+5.0 pp', None),
            ('Empty-clip F1', '↑', 4, '0.0', 431, '43.1', '0 → 43', None),
            ('Count error', '↓ mean absolute', 590, '1.18', 295, '0.59', 'halved', None),
            ('Seconds per clip', '↓', 567, '1.04', 153, '0.28', '3.7×', 'faster')]
    ry = 340
    for i, (k, arrow_, qw, qv, ow, ov, gain, gsub) in enumerate(rows):
        y = ry + i * 128
        line(s, PAD, y, 1040)
        k1 = rich(s, PAD, y + 12, 700, [(k, BONE, True), ('  ' + arrow_, DIM, False)],
                  size=28, font=HEAD)
        bq = rect(s, PAD, y + 56, max(qw, 4), 18, fill=AMBER, radius=3)
        vq = text(s, PAD + max(qw, 4) + 16, y + 50, 240, qv, size=24, color=AMBER, font=MONO)
        bo = rect(s, PAD, y + 80, ow, 34, fill=TEAL, radius=4)
        vo = text(s, PAD + ow + 16, y + 80, 240, ov, size=28, color=BONE, bold=True, font=MONO)
        gy = y + (20 if gsub else 34)
        g = text(s, PAD + 1040 - 340, gy, 340, gain, size=64, color=TEAL, bold=True,
                 font=HEAD, align=PP_ALIGN.RIGHT)
        d = 300 + i * 200
        a += [(k1, d, 'fade'), (bq, d + 80, 'left'), (vq, d + 400, 'fade'),
              (bo, d + 160, 'left'), (vo, d + 450, 'fade'), (g, d + 600, 'pop')]
        if gsub:
            gs = text(s, PAD + 1040 - 340, gy + 76, 340, gsub, size=28, color=MUTE,
                      align=PP_ALIGN.RIGHT)
            a.append((gs, d + 660, 'fade'))
    # ablation panel
    px = PAD + 1136
    pw = 528
    pn = rect(s, px, 296, pw, 596, fill=CARD, line=RGBColor(0x4A, 0x3A, 0x22), radius=16)
    p1 = text(s, px + 40, 332, pw - 80, 'Every add-on cost accuracy', size=32, color=BONE,
              bold=True, font=HEAD)
    p2 = text(s, px + 40, 378, pw - 80, 'modules stacked on the default', size=24, color=DIM, font=MONO)
    a += [(pn, 400, 'fade'), (p1, 450, 'fade'), (p2, 500, 'fade')]
    bars = [(0, 243, '52.0', 'default', True), (124, 205, '44.0', '+router', False),
            (248, 196, '42.0', '+SAHI/IR', False), (372, 187, '40.0', '+merge', False)]
    bbase = 436 + 280
    for i, (bx, bh, val, lab, on) in enumerate(bars):
        x = px + 40 + bx
        bar = rect(s, x, bbase - bh, 72, bh, fill=TEAL if on else TEAL_DK)
        v = text(s, x, bbase - bh + 8, 72, val, size=24, color=INK if on else BONE,
                 bold=True, font=MONO, align=PP_ALIGN.CENTER)
        l = text(s, x - 26, bbase + 16, 124, lab, size=24, color=TEAL if on else MUTE,
                 font=MONO, align=PP_ALIGN.CENTER)
        d = 1400 + i * 160
        a += [(bar, d, 'up'), (v, d + 300, 'fade'), (l, d, 'fade')]
    cap = rich(s, px + 40, 784, pw - 80, [('−12 pp', AMBER, True),
                                          (' over three add-ons. They ship as optional flags.',
                                           MUTE, False)], size=24, lh=1.35)
    a.append((cap, 2200, 'fade'))
    nt = text(s, PAD, 920, 1664, '39 Caltech animal bursts · 30 empty bursts · 1 KABR '
              'aerial clip · 60 stress variants, all disjoint from the 312-clip benchmark',
              size=24, color=DIM)
    a.append((nt, 2400, 'fade'))
    footer(s)
    page_no(s, 8)
    notes(s, 'To rule out tuning to our own test split, we built a separate 130-clip public '
          'benchmark, disjoint from the original 312, and ran every configuration end to end on '
          'an RTX PRO 6000. Left: plain Qwen against our default, A3b - SpeciesNet on detector '
          'crops plus the temporal gate. It wins on all four axes at once: species accuracy 47.0 '
          'to 52.0%; empty-clip F1 from 0 to 43.1, because plain Qwen can never say empty; count '
          'error halved, 1.18 to 0.59; and 3.7 times faster, 1.04 to 0.28 seconds per clip. '
          'Qwen’s rejection prompts can lift F1 to 47.2 or 50.0, but only by dropping '
          'accuracy to 26.0 and 31.0. Right: the ablation. Stacking more modules on the default '
          'lowered accuracy at each step - the viewpoint router to 44.0, SAHI with infrared CLAHE '
          'to 42.0 at more than twice the latency, and track merging to 40.0. So those three ship '
          'as flags, not defaults. On clean camera-trap clips alone, A3b reaches 71.8% against '
          '53.8% for plain Qwen.')
    transition(s)
    animate(s, a)


def slide_demo(prs):
    s = add_slide(prs)
    a = []
    e, t = head(s, 'Live demo · Wildlife Analyzer, Compare tab',
                'Three baseline failures, one honest miss')
    a += [(e, 0, 'fade'), (t, 120, 'fade')]
    cases = [('1 · empty burst', 'imp_empty_blob.png', 'truth: empty', 'Qwen: cat',
              'ours: empty', 'gate finds no lasting animal', False),
             ('2 · night IR, empty', 'imp_ghost.png', 'truth: empty', 'Qwen: raccoon',
              'ours: empty', 'blob rejected, no classifier call', False),
             ('3 · IR hillside', 'imp_coyote.png', 'truth: coyote, 1', 'Qwen: deer, 5',
              'ours: coyote, 3', 'species fixed; count still high', False),
             ('4 · drone herd', 'reg_zebra.png', 'truth: zebra, 18', 'Qwen: zebra, 10',
              'ours: squirrel, 6', 'honest regression: aerial view', True)]
    cw, gap = 392, 32
    for i, (title, img, gt, qw, us, note, bad) in enumerate(cases):
        x = PAD + i * (cw + gap)
        c0 = text(s, x, 292, cw, title, size=24, color=AMBER if bad else TEAL, font=MONO)
        p = picture(s, x, 330, cw, 252, img)
        c1 = text(s, x, 604, cw, gt, size=24, color=BONE, font=MONO)
        c2 = text(s, x, 640, cw, qw, size=24, color=AMBER, font=MONO)
        c3 = text(s, x, 676, cw, us, size=24, color=AMBER if bad else TEAL, font=MONO)
        c4 = text(s, x, 718, cw, note, size=24, color=MUTE, lh=1.3)
        d = 200 + i * 180
        a += [(c0, d, 'fade'), (p, d + 40, 'fade'), (c1, d + 120, 'fade'),
              (c2, d + 170, 'fade'), (c3, d + 240, 'fade'), (c4, d + 300, 'fade')]
    line(s, PAD, 800, 1664)
    r1 = text(s, PAD, 824, 100, 'Run', size=24, color=TEAL, font=MONO)
    r2 = text(s, PAD, 858, 880, 'bash run_app.sh → Compare → upload clip, enter '
              'expected species and count', size=24, color=MUTE, lh=1.3)
    r3 = text(s, PAD + 940, 824, 200, 'Measured', size=24, color=TEAL, font=MONO)
    r4 = text(s, PAD + 940, 858, 724, '3.2–3.4 s per warm clip · 0.96 s empty · '
              'offline backup: python -m demo.app', size=24, color=MUTE, lh=1.3)
    a += [(r1, 1100, 'fade'), (r2, 1140, 'fade'), (r3, 1200, 'fade'), (r4, 1240, 'fade')]
    footer(s)
    page_no(s, 9)
    notes(s, 'The live demo runs these four clips through the Compare tab, which runs the '
          'paper-style Qwen pipeline and ours side by side on one upload. The labels shown are '
          'the recorded outputs from the public confirmatory run. Clip 1: an empty burst where '
          'Qwen invented a cat from a lens flare; our temporal gate finds no animal that persists '
          'across frames and returns empty. Clip 2: a night infrared burst with an out-of-focus '
          'blob; Qwen said raccoon, we return empty before any classifier runs - a checked empty '
          'clip took 0.96 seconds. Clip 3: an infrared hillside; Qwen said five deer, we name the '
          'coyote, though our count of three is still wrong. Clip 4, shown on purpose: the '
          '18-zebra drone herd, which Qwen got right and our camera-trap specialist calls '
          'squirrel - the aerial weakness. Warm clips took 3.22 to 3.37 seconds; the first run '
          'with model loading took 12.87 seconds, so preload before presenting. If live inference '
          'fails, python -m demo.app serves the curated failures and recorded results offline.')
    transition(s)
    animate(s, a)


def slide_closing(prs):
    s = add_slide(prs)
    a = []
    e, t = head(s, 'Insights and contributions', 'What we built, and what we learned')
    a += [(e, 0, 'fade'), (t, 120, 'fade')]
    h1 = text(s, PAD, 296, 900, 'Contributions', size=24, color=TEAL, font=MONO, caps=True, space=2)
    h2 = text(s, PAD + 996, 296, 668, 'Insights', size=24, color=AMBER, font=MONO, caps=True, space=2)
    a += [(h1, 200, 'fade'), (h2, 250, 'fade')]
    contrib = [('01', 'Stress benchmark', '312 clips, 4 controlled degradations, grouped splits'),
               ('02', 'Faithful baseline', 'Real-Wild-VLM + SA-FARI rebuilt, every deviation documented'),
               ('03', 'Failure analysis', 'per-stage root causes on dev and held-out clips'),
               ('04', 'Detector-first pipeline', '2× accuracy, 10.7× faster than the baseline'),
               ('05', 'Confirmatory ablation', 'A0–A7 on 130 fresh public clips'),
               ('06', 'Wildlife Analyzer', 'local app with Analyze, Compare and Batch')]
    for i, (n, k, d) in enumerate(contrib):
        y = 344 + i * 84
        c0 = text(s, PAD, y + 4, 60, n, size=24, color=DIM, font=MONO)
        c1 = text(s, PAD + 68, y, 820, k, size=28, color=BONE, bold=True, font=HEAD)
        c2 = text(s, PAD + 68, y + 38, 820, d, size=24, color=MUTE, lh=1.3)
        d_ = 300 + i * 120
        a += [(c0, d_, 'fade'), (c1, d_, 'fade'), (c2, d_ + 40, 'fade')]
    ins = [('Separate finding from naming',
            'Detect and gate first; a specialist on crops beats a 7B VLM on full frames.'),
           ('Specialists have borders',
            'SpeciesNet: 33.3% from the air, where BioCLIP keeps 73.3%.'),
           ('Ablate before you add', 'Of five fixes, two made the default.')]
    for i, (k, d) in enumerate(ins):
        y = 344 + i * 156
        rect(s, PAD + 996, y, 6, 110, fill=AMBER)
        i1 = text(s, PAD + 1028, y, 636, k, size=32, color=BONE, bold=True, font=HEAD)
        i2 = text(s, PAD + 1028, y + 46, 636, d, size=24, color=MUTE, lh=1.35)
        d_ = 500 + i * 200
        a += [(i1, d_, 'fade'), (i2, d_ + 50, 'fade')]
    line(s, PAD, 856, 1664, color=TEAL)
    th = text(s, PAD, 884, 900, 'Thank you. Questions?', size=40, color=BONE, bold=True, font=HEAD)
    rp = text(s, PAD + 900, 894, 764,
              'github.com/Saif1Shahzad/wildlife-recognition-stress-test', size=24,
              color=DIM, font=MONO, align=PP_ALIGN.RIGHT)
    a += [(th, 1400, 'fade'), (rp, 1500, 'fade')]
    notes(s, 'Our contributions: a 312-clip stress benchmark with controlled degradations and '
          'leak-free grouped splits; a faithful, separately packaged rebuild of the Real-Wild-VLM '
          'and SA-FARI baselines with documented deviations; a per-stage failure analysis on dev '
          'and held-out clips; a detector-first pipeline that doubles exact-label accuracy and '
          'runs 10.7 times faster; a confirmatory A0-A7 ablation on 130 fresh public clips; and a '
          'local Wildlife Analyzer app. Three insights. Separate finding from naming: detection '
          'and multi-frame empty gating first, then a specialist classifier on crops. Specialists '
          'have domain borders: SpeciesNet is strong on ground camera traps but falls to 33.3% '
          'from the air, where BioCLIP keeps 73.3%. And ablate before you add: of five fixes we '
          'built, the specialist crops and the temporal gate made the default; the router, SAHI '
          'with CLAHE, and track merging stay as flags. Thank you - happy to take questions or '
          'run another clip live.')
    transition(s)
    animate(s, a)


def main():
    prs = new_deck()
    for fn in (slide_cover, slide_hazards, slide_baseline, slide_failures, slide_pipeline,
               slide_results, slide_stress, slide_confirm, slide_demo, slide_closing):
        fn(prs)
    prs.save(OUT)
    print(f'wrote {OUT}  ({OUT.stat().st_size / 1024:.0f} KB, {len(prs.slides.__iter__.__self__._sldIdLst)} slides)')


if __name__ == '__main__':
    main()
