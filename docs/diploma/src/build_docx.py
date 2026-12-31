"""Сборка черновика главы в .docx: нумерация ссылок по порядку упоминания, список литературы, оформление."""
import os, re, sys
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, Cm
from docx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bibliography import BIB

src = open(os.path.join(HERE, "chapters.md"), encoding="utf-8").read()

# 1) нумерация по первому упоминанию
order = []
def _num(m):
    keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
    nums = []
    for k in keys:
        if k not in BIB:
            raise KeyError(f"нет записи в библиографии: {k}")
        if k not in order:
            order.append(k)
        nums.append(order.index(k) + 1)
    return "[" + ", ".join(str(n) for n in nums) + "]"
text = re.sub(r"\[((?:@[\w]+)(?:;\s*@[\w]+)*)\]", _num, src)
unused = [k for k in BIB if k not in order]
if unused:
    print("WARNING: не упомянуты в тексте:", unused)

# 2) документ
doc = Document()
for s in doc.sections:
    s.left_margin, s.right_margin, s.top_margin, s.bottom_margin = Cm(3), Cm(1.5), Cm(2), Cm(2)
st = doc.styles["Normal"]
st.font.name = "Times New Roman"; st.font.size = Pt(14)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.line_spacing = 1.5
st.paragraph_format.first_line_indent = Cm(1.25)
st.paragraph_format.space_after = Pt(0)
for name, size in [("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 14)]:
    h = doc.styles[name]
    h.font.name = "Times New Roman"; h.font.size = Pt(size); h.font.bold = True
    h.font.color.rgb = None
    h.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    h.paragraph_format.first_line_indent = Cm(0)
    h.paragraph_format.space_before = Pt(12); h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.keep_with_next = True
doc.styles["Heading 1"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

def add_runs(p, line):
    parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", line)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`") and part.endswith("`"):
            r = p.add_run(part[1:-1]); r.font.name = "Courier New"; r.font.size = Pt(12)
        else:
            p.add_run(part)

FORMULA = re.compile(r"^(ROP|MSE|log ROP|ROP_max)\b.*=|^ROP ≤")
lines = text.split("\n")
buf = []
def flush():
    global buf
    if buf:
        p = doc.add_paragraph(); add_runs(p, " ".join(buf).strip())
        buf = []

table_rows = []
def flush_table():
    global table_rows
    if not table_rows:
        return
    rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in table_rows if not re.match(r"^\|\s*-", r.strip())]
    ncol = max(len(r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=ncol)
    t.style = doc.styles["Table Grid"]
    for i, r in enumerate(rows):
        for j in range(ncol):
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(r[j] if j < len(r) else "")
            run.font.size = Pt(11)
            run.bold = (i == 0)
    doc.add_paragraph().paragraph_format.first_line_indent = Cm(0)
    table_rows = []

for line in lines:
    s = line.rstrip()
    if s.startswith("|"):
        flush(); table_rows.append(s); continue
    if table_rows:
        flush_table()
    if s.startswith("Таблица ") or s.startswith("Примечание."):
        flush()
        p = doc.add_paragraph(); p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.0; p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(6)
        add_runs(p, s)
        for r in p.runs:
            r.font.size = Pt(12)
        continue
    if not s:
        flush(); continue
    if s.startswith("### "):
        flush(); doc.add_heading(s[4:], level=3)
    elif s.startswith("## "):
        flush(); doc.add_heading(s[3:], level=2)
    elif s.startswith("# "):
        flush()
        p = doc.add_heading(s[2:], level=1)
        p.paragraph_format.page_break_before = not s.startswith("# ВВЕДЕНИЕ") and True
    elif s.startswith("1. ") or s.startswith("2. ") or s.startswith("3. ") or s.startswith("4. ") or s.startswith("5. ") or s.startswith("6. "):
        flush(); p = doc.add_paragraph(); add_runs(p, s); p.paragraph_format.first_line_indent = Cm(0); p.paragraph_format.left_indent = Cm(1.25)
    elif FORMULA.search(s) and len(s) < 160:
        flush(); p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0); add_runs(p, s)
    else:
        buf.append(s)
flush()

flush_table()
# 3) список литературы в порядке упоминания
p = doc.add_heading("СПИСОК ЛИТЕРАТУРЫ", level=1)
p.paragraph_format.page_break_before = True
for i, k in enumerate(order, 1):
    q = doc.add_paragraph(); q.paragraph_format.first_line_indent = Cm(0)
    q.paragraph_format.left_indent = Cm(0.75); q.paragraph_format.line_spacing = 1.0
    q.paragraph_format.space_after = Pt(6)
    q.add_run(f"{i}. {BIB[k]}").font.size = Pt(12)

out = os.path.join(HERE, "..", "Диплом_введение_главы_1-4_заключение_черновик.docx")
doc.save(out)
words = len(re.findall(r"\w+", src))
print("saved", os.path.normpath(out), "| слов в тексте:", words, "| источников:", len(order))
print("порядок ссылок:", order)
