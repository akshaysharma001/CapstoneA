"""Minimal Markdown -> DOCX for the capstone report: headings, paragraphs, bullets,
pipe tables, fenced code, blockquotes, bold and inline code."""
import re, sys
from docx import Document
import os
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.text import WD_ALIGN_PARAGRAPH

src, dst = sys.argv[1], sys.argv[2]
lines = open(src, encoding="utf-8").read().splitlines()

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(10.5)


def add_runs(paragraph, text):
    """Render **bold** and `code` spans."""
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        else:
            paragraph.add_run(part)


def flush_table(rows):
    header, body = rows[0], [r for r in rows[1:] if not re.fullmatch(r"[\s|:-]+", "|".join(r))]
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Light Grid Accent 1"
    for cell, text in zip(table.rows[0].cells, header):
        cell.paragraphs[0].clear() if hasattr(cell.paragraphs[0], "clear") else None
        add_runs(cell.paragraphs[0], text)
        for run in cell.paragraphs[0].runs:
            run.bold = True
    for row in body:
        cells = table.add_row().cells
        for cell, text in zip(cells, row + [""] * (len(header) - len(row))):
            add_runs(cell.paragraphs[0], text)
    doc.add_paragraph()


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


i, table_rows, in_code, code_buf = 0, [], False, []
while i < len(lines):
    line = lines[i]

    if line.startswith("```"):
        if in_code:
            para = doc.add_paragraph()
            run = para.add_run("\n".join(code_buf))
            run.font.name = "Consolas"
            run.font.size = Pt(8.5)
            para.paragraph_format.left_indent = Pt(12)
            para.paragraph_format.space_after = Pt(10)
            code_buf, in_code = [], False
        else:
            in_code = True
        i += 1
        continue
    if in_code:
        code_buf.append(line)
        i += 1
        continue

    if line.strip().startswith("|"):
        table_rows.append(split_row(line))
        i += 1
        continue
    if table_rows:
        flush_table(table_rows)
        table_rows = []

    stripped = line.strip()
    if not stripped:
        i += 1
        continue
    if re.fullmatch(r"-{3,}", stripped):
        doc.add_paragraph()
        i += 1
        continue

    heading = re.match(r"^(#{1,4})\s+(.*)", stripped)
    if heading:
        level = len(heading.group(1))
        para = doc.add_heading(level=level)
        add_runs(para, heading.group(2))
        i += 1
        continue

    if stripped.startswith(">"):
        # "[Insert figure: `path.png`]" embeds the image itself; every other
        # blockquote stays a styled placeholder line for the author to replace.
        figure = re.search(r"\[Insert figure: `([^`]+)`\]", stripped)
        if figure and os.path.exists(figure.group(1)):
            doc.add_picture(figure.group(1), width=Inches(6.2))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1
            continue
        para = doc.add_paragraph()
        add_runs(para, stripped.lstrip("> ").strip())
        para.paragraph_format.left_indent = Pt(18)
        for run in para.runs:
            run.italic = True
            run.font.color.rgb = RGBColor(0x8A, 0x50, 0x00)
        i += 1
        continue

    bullet = re.match(r"^(\s*)[-*]\s+(.*)", line)
    if bullet:
        indent = len(bullet.group(1))
        para = doc.add_paragraph(style="List Bullet" if indent < 2 else "List Bullet 2")
        add_runs(para, bullet.group(2))
        i += 1
        continue

    numbered = re.match(r"^(\s*)\d+\.\s+(.*)", line)
    if numbered:
        para = doc.add_paragraph(style="List Number")
        add_runs(para, numbered.group(2))
        i += 1
        continue

    para = doc.add_paragraph()
    add_runs(para, stripped)
    para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    i += 1

if table_rows:
    flush_table(table_rows)

doc.save(dst)
print(f"wrote {dst}")
