"""Оценка числа страниц .docx без Word/LibreOffice.

Ширина символов берётся из DejaVu Serif (PIL) и умножается на коэффициент 0.82,
чтобы приблизить метрики Times New Roman (DejaVu шире примерно на 18%).
Параметры страницы и абзацев читаются из самого документа: A4, поля 3/1.5/2/2 см,
Normal 14 pt, полуторный интервал, абзацный отступ 1.25 см, заголовки H1 с разрывом
страницы. Таблицы: 11 pt одинарный интервал. Оценка приблизительная (±10%).
"""
import sys
from docx import Document
from docx.shared import Pt, Cm
from PIL import ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"
SCALE = 0.82
PAGE_H = (29.7 - 2 - 2) * 72 / 2.54       # высота области текста, pt
TEXT_W = (21.0 - 3 - 1.5) * 72 / 2.54     # ширина области текста, pt

_fonts = {}
def font(size):
    if size not in _fonts:
        _fonts[size] = ImageFont.truetype(FONT, size=int(round(size * 10)))
    return _fonts[size]

def text_width(s, size):
    return font(size).getlength(s) / 10.0 * SCALE

def wrap_lines(text, size, width, first_indent=0.0):
    words = text.split(" ")
    lines, cur, cur_w = 0, "", first_indent
    if not text:
        return 1
    for w in words:
        cand = (cur + " " + w) if cur else w
        if cur_w + text_width(cand, size) - (0 if not cur else 0) <= width or not cur:
            cur = cand
        else:
            lines += 1
            cur = w
            cur_w = 0
    return lines + 1

def estimate(path):
    doc = Document(path)
    pages, y = 1, 0.0
    LH_BODY = 14 * 1.15 * 1.5          # высота строки при полуторном интервале
    def new_page():
        nonlocal pages, y
        pages += 1; y = 0.0
    def place(height, keep=False):
        nonlocal y
        if y + height > PAGE_H:
            new_page()
        y += height
    body = doc.element.body
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    for child in body.iterchildren():
        tag = child.tag.split("}")[1]
        if tag == "p":
            p = Paragraph(child, doc)
            style = p.style.name
            txt = p.text
            if style.startswith("Heading 1"):
                if y > 0:
                    new_page()
                place(16 * 1.2 * 1.0 + 18)
                continue
            if style.startswith("Heading"):
                lines = wrap_lines(txt, 14, TEXT_W)
                place(lines * 14 * 1.2 + 18)
                continue
            size = 14
            if p.runs and p.runs[0].font.size:
                size = p.runs[0].font.size.pt
            if size < 13:
                lh = size * 1.2
                indent = 0
            else:
                lh = LH_BODY
                indent = 0 if (p.paragraph_format.first_line_indent in (0, None) and
                              p.paragraph_format.first_line_indent is not None) else 1.25 * 72 / 2.54
                if p.paragraph_format.first_line_indent is None:
                    indent = 1.25 * 72 / 2.54
            if p.paragraph_format.first_line_indent is not None and p.paragraph_format.first_line_indent.cm == 0:
                indent = 0
            if not txt.strip():
                place(LH_BODY * 0.5)
                continue
            lines = wrap_lines(txt, size, TEXT_W, indent)
            sa = p.paragraph_format.space_after.pt if p.paragraph_format.space_after else 0
            sb = p.paragraph_format.space_before.pt if p.paragraph_format.space_before else 0
            # абзац может переходить через границу страницы построчно
            total = lines * lh + sa + sb
            while total > 0:
                room = PAGE_H - y
                if total <= room:
                    y += total; total = 0
                else:
                    total -= room
                    new_page()
        elif tag == "tbl":
            t = Table(child, doc)
            for row in t.rows:
                cell_lines = 1
                for c in row.cells:
                    cw = TEXT_W / len(row.cells) - 8
                    cell_lines = max(cell_lines, wrap_lines(c.text, 11, cw))
                place(cell_lines * 11 * 1.2 + 4)
    return pages

if __name__ == "__main__":
    print("оценка страниц:", estimate(sys.argv[1]))
