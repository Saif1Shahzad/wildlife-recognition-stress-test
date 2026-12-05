"""Compile report/final_report.md into a formatted academic PDF via ReportLab."""
from pathlib import Path
import re
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / 'report' / 'final_report.md'
PDF_PATH = ROOT / 'report' / 'final_report.pdf'


def format_inline(text):
    escaped = escape(text)
    escaped = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', escaped)
    escaped = re.sub(r'\*([^*]+)\*', r'<i>\1</i>', escaped)
    escaped = re.sub(r'`([^`]+)`', r'<font name="Courier" size="9">\1</font>', escaped)
    return escaped


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont('Helvetica', 8.5)
    canvas.setFillColor(colors.HexColor('#64748B'))
    canvas.drawRightString(LETTER[0] - 0.75 * inch, 0.48 * inch, f'Page {doc.page}')
    canvas.drawString(0.75 * inch, 0.48 * inch, 'Wildlife Recognition Stress Test — Final Technical Report')
    canvas.restoreState()


def build_pdf():
    base_styles = getSampleStyleSheet()
    styles = {
        'title': ParagraphStyle(
            'ReportTitle', parent=base_styles['Title'], fontName='Helvetica-Bold',
            fontSize=17, leading=21, textColor=colors.HexColor('#0F172A'), spaceAfter=8, alignment=0,
        ),
        'meta': ParagraphStyle(
            'Meta', parent=base_styles['Normal'], fontName='Helvetica', fontSize=9.5,
            leading=13, textColor=colors.HexColor('#475569'), spaceAfter=10,
        ),
        'h2': ParagraphStyle(
            'H2', parent=base_styles['Heading2'], fontName='Helvetica-Bold',
            fontSize=12.5, leading=16, textColor=colors.HexColor('#1E293B'),
            spaceBefore=12, spaceAfter=5, keepWithNext=True,
        ),
        'h3': ParagraphStyle(
            'H3', parent=base_styles['Heading3'], fontName='Helvetica-Bold',
            fontSize=10.5, leading=14, textColor=colors.HexColor('#334155'),
            spaceBefore=8, spaceAfter=3, keepWithNext=True,
        ),
        'body': ParagraphStyle(
            'Body', parent=base_styles['Normal'], fontName='Times-Roman',
            fontSize=10.2, leading=14.2, textColor=colors.HexColor('#1E293B'), spaceAfter=6,
        ),
        'bullet': ParagraphStyle(
            'Bullet', parent=base_styles['Normal'], fontName='Times-Roman',
            fontSize=10.0, leading=13.8, leftIndent=16, bulletIndent=6,
            textColor=colors.HexColor('#1E293B'), spaceAfter=4,
        ),
        'caption': ParagraphStyle(
            'Caption', parent=base_styles['Normal'], fontName='Helvetica-Oblique',
            fontSize=8.5, leading=11, textColor=colors.HexColor('#475569'),
            alignment=1, spaceBefore=3, spaceAfter=8,
        ),
    }

    lines = MD_PATH.read_text(encoding='utf-8').splitlines()
    story = []
    i = 0
    max_width = LETTER[0] - 1.5 * inch

    while i < len(lines):
        line = lines[i].strip()
        if not line or line == '---':
            i += 1
            continue
        if line.startswith('# '):
            story.append(Paragraph(format_inline(line[2:].strip()), styles['title']))
            i += 1
            continue
        if line.startswith('**Authors:**') or line.startswith('**Repository:**'):
            story.append(Paragraph(format_inline(line), styles['meta']))
            i += 1
            continue
        if line.startswith('## '):
            story.append(Paragraph(format_inline(line[3:].strip()), styles['h2']))
            i += 1
            continue
        if line.startswith('### '):
            story.append(Paragraph(format_inline(line[4:].strip()), styles['h3']))
            i += 1
            continue
        m_img = re.match(r'^!\[([^\]]*)\]\(([^)]+)\)$', line)
        if m_img:
            caption_txt, rel_path = m_img.group(1), m_img.group(2)
            img_path = ROOT / rel_path
            if img_path.is_file():
                with PILImage.open(img_path) as im:
                    w_px, h_px = im.size
                target_w = min(max_width, 6.4 * inch)
                target_h = target_w * (h_px / w_px)
                max_height = 7.4 * inch
                if target_h > max_height:
                    target_h = max_height
                    target_w = target_h * (w_px / h_px)
                story.append(Spacer(1, 4))
                story.append(RLImage(str(img_path), width=target_w, height=target_h))
                story.append(Paragraph(format_inline(caption_txt), styles['caption']))
            i += 1
            continue
        if line.startswith('|'):
            table_rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                cells = [c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r'[-: ]+', c) for c in cells):
                    table_rows.append(cells)
                i += 1
            if table_rows:
                styled_rows = [
                    [Paragraph(format_inline(cell), ParagraphStyle(
                        'Tbl', fontName='Helvetica-Bold' if r_idx == 0 else 'Helvetica',
                        fontSize=8.3, leading=10.5,
                        textColor=colors.white if r_idx == 0 else colors.HexColor('#1E293B'),
                    )) for cell in row]
                    for r_idx, row in enumerate(table_rows)
                ]
                col_count = len(styled_rows[0])
                col_widths = [max_width * 0.28] + [(max_width * 0.72) / max(1, col_count - 1)] * (col_count - 1)
                tbl = Table(styled_rows, colWidths=col_widths, repeatRows=1)
                tbl.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0F172A')),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFC')]),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                    ('TOPPADDING', (0, 0), (-1, -1), 5),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
                ]))
                story.append(Spacer(1, 4))
                story.append(tbl)
                story.append(Spacer(1, 8))
            continue
        if re.match(r'^(\d+\.|-)\s+', line):
            marker = '•' if line.startswith('- ') else line.split('.', 1)[0] + '.'
            content = re.sub(r'^(\d+\.|-)\s+', '', line)
            story.append(Paragraph(f'<bullet>{escape(marker)}</bullet>{format_inline(content)}', styles['bullet']))
            i += 1
            continue

        para_lines = [line]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if not nxt or nxt.startswith(('#', '|', '!', '---')) or re.match(r'^(\d+\.|-)\s+', nxt):
                break
            para_lines.append(nxt)
            i += 1
        story.append(Paragraph(format_inline(' '.join(para_lines)), styles['body']))

    doc = SimpleDocTemplate(
        str(PDF_PATH), pagesize=LETTER,
        leftMargin=0.75 * inch, rightMargin=0.75 * inch,
        topMargin=0.72 * inch, bottomMargin=0.72 * inch,
        title='Wildlife Recognition Stress Test — Final Technical Report',
    )
    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f'Built {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)')


if __name__ == '__main__':
    build_pdf()
