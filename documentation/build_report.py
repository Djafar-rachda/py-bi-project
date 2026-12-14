"""Assemble and render the PyBI Studio technical report.

The single source of truth is ``documentation/_parts/*.md``. This script:

1. expands the table of contents, list of figures and list of tables;
2. validates figure/table numbering, image paths and table shapes;
3. writes ``Technical_Report_PyBI_Studio.md``;
4. renders ``Technical_Report_PyBI_Studio.docx`` with python-docx;
5. renders ``Technical_Report_PyBI_Studio.pdf`` with reportlab.

Run from the project root:

    .venv/bin/python documentation/build_report.py
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import matplotlib
from PIL import Image

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table as RLTable,
    TableStyle,
)

DOC = Path(__file__).resolve().parent
PROJECT = DOC.parent
PARTS = sorted((DOC / "_parts").glob("*.md"))
MD_OUT = DOC / "Technical_Report_PyBI_Studio.md"
DOCX_OUT = DOC / "Technical_Report_PyBI_Studio.docx"
PDF_OUT = DOC / "Technical_Report_PyBI_Studio.pdf"

NAVY = "0B2545"
NAVY_RGB = RGBColor(0x0B, 0x25, 0x45)
MUTED_RGB = RGBColor(0x5C, 0x6B, 0x7A)
ACCENT = "1B6CA8"
MUTED = "5C6B7A"
LIGHT = "F3F6FB"
GRID = "CBD5E1"

BODY_FONT = "Body"
MONO_FONT = "Mono"


# ---------------------------------------------------------------------------
# 1. Assemble and validate the Markdown source
# ---------------------------------------------------------------------------


def read_source() -> tuple[dict[str, str], str]:
    text = "\n\n".join(part.read_text(encoding="utf-8") for part in PARTS)
    match = re.search(r"<!-- COVER_START -->(.*?)<!-- COVER_END -->", text, re.S)
    if not match:
        raise SystemExit("cover block not found")
    cover: dict[str, str] = {}
    for line in match.group(1).strip().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            cover[key.strip()] = value.strip()
    body = text[: match.start()] + text[match.end() :]
    return cover, body


def heading_list(body: str) -> list[tuple[int, str]]:
    skip = {
        "Table of Contents",
        "List of Figures",
        "List of Tables",
        "List of Abbreviations",
    }
    entries: list[tuple[int, str]] = []
    for line in body.splitlines():
        m = re.match(r"^(#{1,2}) (.+)$", line)
        if not m:
            continue
        level = len(m.group(1))
        title = m.group(2).strip()
        if title in skip:
            continue
        entries.append((level, title))
    return entries


def expand_toc(body: str) -> str:
    lines = ["## Contents", ""]
    for level, title in heading_list(body):
        if level == 1:
            lines.append(f"- **{title}**")
        else:
            lines.append(f"  - {title}")
    return body.replace("<!-- TOC -->", "\n".join(lines))


CAPTION_RE = re.compile(r"^\*(Figure|Table) ([0-9]+(?:\.[0-9]+)?) — (.*)\*$")


def expand_captions(body: str, kind: str) -> str:
    items = []
    for line in body.splitlines():
        m = CAPTION_RE.match(line.strip())
        if m and m.group(1) == kind:
            items.append(f"- {kind} {m.group(2)} — {m.group(3)}")
    return "\n".join(items)


def validate(body: str) -> None:
    figures = []
    tables = []
    for line in body.splitlines():
        m = CAPTION_RE.match(line.strip())
        if m:
            (figures if m.group(1) == "Figure" else tables).append(m.group(2))

    numeric_figures = [int(v) for v in figures if "." not in v]
    if numeric_figures != list(range(1, len(numeric_figures) + 1)):
        raise SystemExit(f"figure numbering is not sequential: {numeric_figures}")

    numeric_tables = [int(v) for v in tables if "." not in v]
    if numeric_tables != list(range(1, len(numeric_tables) + 1)):
        raise SystemExit(f"table numbering is not sequential: {numeric_tables}")

    for path in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", body):
        if not (DOC / path).resolve().exists():
            raise SystemExit(f"missing image: {path}")

    lines = body.splitlines()
    for i in range(len(lines) - 1):
        if not lines[i].startswith("|"):
            continue
        if not re.match(r"^\|[\s:|-]+\|$", lines[i + 1]):
            continue
        expected = len(split_row(lines[i]))
        j = i + 2
        while j < len(lines) and lines[j].startswith("|"):
            if len(split_row(lines[j])) != expected:
                raise SystemExit(
                    f"table column mismatch near: {lines[i][:70]!r} "
                    f"(header {expected}, row {len(split_row(lines[j]))})"
                )
            j += 1

    print(f"validated {len(numeric_figures)} figures and {len(numeric_tables)} tables")


def assemble() -> tuple[dict[str, str], str]:
    cover, body = read_source()
    body = expand_toc(body)
    body = body.replace("<!-- LIST_OF_FIGURES -->", expand_captions(body, "Figure"))
    body = body.replace("<!-- LIST_OF_TABLES -->", expand_captions(body, "Table"))
    validate(body)
    header = (
        "<!-- Generated by documentation/build_report.py. "
        "Edit documentation/_parts/*.md, not this file. -->\n\n"
    )
    MD_OUT.write_text(header + body, encoding="utf-8")
    print("wrote", MD_OUT)
    return cover, body


# ---------------------------------------------------------------------------
# Markdown parsing shared by both renderers
# ---------------------------------------------------------------------------


def split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def parse_blocks(body: str):
    """Yield (kind, payload) blocks from the expanded Markdown."""

    lines = body.splitlines()
    i = 0
    paragraph: list[str] = []

    def flush():
        nonlocal paragraph
        if paragraph:
            text = " ".join(part.strip() for part in paragraph).strip()
            if text:
                yield ("p", text)
            paragraph = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            yield from flush()
            i += 1
            continue

        if stripped.startswith("<!--"):
            yield from flush()
            i += 1
            continue

        if stripped.startswith("```"):
            yield from flush()
            code = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            yield ("code", "\n".join(code))
            continue

        if stripped.startswith("!["):
            yield from flush()
            m = re.match(r"!\[[^\]]*\]\(([^)]+)\)", stripped)
            if m:
                yield ("img", m.group(1))
            i += 1
            continue

        m = re.match(r"^(#{1,3}) (.+)$", stripped)
        if m:
            yield from flush()
            yield (f"h{len(m.group(1))}", m.group(2).strip())
            i += 1
            continue

        if re.match(r"^\s*- ", line):
            yield from flush()
            level = (len(line) - len(line.lstrip())) // 2
            items = []
            while i < len(lines) and re.match(r"^\s*- ", lines[i]):
                indent = (len(lines[i]) - len(lines[i].lstrip())) // 2
                items.append((indent, re.sub(r"^\s*- ", "", lines[i]).strip()))
                i += 1
            yield ("bullets", items)
            continue

        if re.match(r"^\d+\. ", stripped):
            yield from flush()
            items = []
            while i < len(lines) and re.match(r"^\d+\. ", lines[i].strip()):
                items.append(re.sub(r"^\d+\. ", "", lines[i].strip()))
                i += 1
            yield ("numbered", items)
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and re.match(
            r"^\|[\s:|-]+\|$", lines[i + 1].strip()
        ):
            yield from flush()
            header = split_row(stripped)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            yield ("table", (header, rows))
            continue

        if stripped.startswith("> "):
            yield from flush()
            yield ("quote", stripped[2:].strip())
            i += 1
            continue

        caption = CAPTION_RE.match(stripped)
        if caption:
            yield from flush()
            yield ("caption", stripped.strip("*"))
            i += 1
            continue

        paragraph.append(stripped)
        i += 1

    yield from flush()


def calculate_weights(rows: list[list[str]]) -> list[float]:
    columns = len(rows[0])
    lengths = []
    for index in range(columns):
        longest = max(
            (len(re.sub(r"[`*]", "", row[index])) for row in rows if index < len(row)),
            default=8,
        )
        lengths.append(min(max(longest, 7), 58))
    total = float(sum(lengths)) or 1.0
    return [value / total for value in lengths]


# ---------------------------------------------------------------------------
# 2. DOCX rendering
# ---------------------------------------------------------------------------


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=60, bottom=60, left=90, right=90) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for tag, value in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{tag}")
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")
        mar.append(node)
    tc_pr.append(mar)


def repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def cant_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    node = OxmlElement("w:cantSplit")
    node.set(qn("w:val"), "true")
    tr_pr.append(node)


def add_page_field(paragraph) -> None:
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(text)
    run._r.append(fld_end)


def add_inline_runs(paragraph, text: str, size: float | None = None) -> None:
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    position = 0
    for match in pattern.finditer(text):
        if match.start() > position:
            run = paragraph.add_run(text[position : match.start()])
            if size:
                run.font.size = Pt(size)
        token = match.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        else:
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        if size:
            run.font.size = Pt(size)
        position = match.end()
    if position < len(text):
        run = paragraph.add_run(text[position:])
        if size:
            run.font.size = Pt(size)


def configure_docx_styles(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")

    for name, size, color, before, after in (
        ("Heading 1", 18, NAVY_RGB, 0, 14),
        ("Heading 2", 14, NAVY_RGB, 14, 8),
        ("Heading 3", 11.5, NAVY_RGB, 10, 6),
    ):
        style = doc.styles[name]
        style.font.name = "Arial"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
        style.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")


def build_docx(cover: dict[str, str], body: str) -> None:
    doc = Document()
    configure_docx_styles(doc)

    section = doc.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.different_first_page_header_footer = True

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = header.add_run("PyBI Studio — Technical Report")
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED_RGB
    run.font.name = "Arial"

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_field(footer)
    for run in footer.runs:
        run.font.size = Pt(8)
        run.font.color.rgb = MUTED_RGB

    # Cover
    for _ in range(5):
        doc.add_paragraph()
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run(cover.get("TITLE", "PyBI Studio"))
    run.font.size = Pt(36)
    run.font.bold = True
    run.font.color.rgb = NAVY_RGB
    run.font.name = "Arial"

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run(cover.get("SUBTITLE", ""))
    run.font.size = Pt(17)
    run.font.color.rgb = RGBColor(0x1B, 0x3A, 0x5C)
    run.font.name = "Arial"

    rule = doc.add_paragraph()
    rule.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = rule.add_run("─" * 34)
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(0x1B, 0x6C, 0xA8)

    kind = doc.add_paragraph()
    kind.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = kind.add_run(cover.get("KIND", "Technical Report"))
    run.font.size = Pt(12)
    run.font.bold = True
    run.font.color.rgb = MUTED_RGB
    run.font.name = "Arial"

    for _ in range(4):
        doc.add_paragraph()

    fields = [
        ("Author", cover.get("AUTHOR", "")),
        ("Institution", cover.get("INSTITUTION", "")),
        ("Programme", cover.get("PROGRAM", "")),
        ("Supervisor", cover.get("SUPERVISOR", "")),
        ("Academic year", cover.get("YEAR", "")),
    ]
    for label, value in fields:
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(2)
        run = paragraph.add_run(f"{label}: ")
        run.font.size = Pt(10.5)
        run.font.bold = True
        run.font.color.rgb = MUTED_RGB
        run.font.name = "Arial"
        run = paragraph.add_run(value)
        run.font.size = Pt(10.5)
        run.font.name = "Arial"

    doc.add_page_break()

    first_h1 = True
    for kind, payload in parse_blocks(body):
        if kind == "h1":
            if not first_h1:
                doc.add_page_break()
            first_h1 = False
            doc.add_heading(payload, level=1)
        elif kind == "h2":
            doc.add_heading(payload, level=2)
        elif kind == "h3":
            doc.add_heading(payload, level=3)
        elif kind == "p":
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_inline_runs(paragraph, payload)
        elif kind == "caption":
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_before = Pt(2)
            paragraph.paragraph_format.space_after = Pt(12)
            text = payload
            if text.startswith("Table "):
                paragraph.paragraph_format.keep_with_next = True
            if re.match(r"^(Figure|Table) ", text):
                label, rest = text.split(" — ", 1)
                run = paragraph.add_run(label + " — ")
                run.bold = True
                run.italic = True
                run.font.size = Pt(9)
                run.font.color.rgb = MUTED_RGB
                run = paragraph.add_run(rest)
                run.italic = True
                run.font.size = Pt(9)
                run.font.color.rgb = MUTED_RGB
            else:
                run = paragraph.add_run(text)
                run.italic = True
                run.font.size = Pt(9)
                run.font.color.rgb = MUTED_RGB
        elif kind == "bullets":
            for level, item in payload:
                style = "List Bullet 2" if level else "List Bullet"
                paragraph = doc.add_paragraph(style=style)
                paragraph.paragraph_format.space_after = Pt(2)
                add_inline_runs(paragraph, item)
        elif kind == "numbered":
            for index, item in enumerate(payload, 1):
                paragraph = doc.add_paragraph()
                paragraph.paragraph_format.left_indent = Cm(0.75)
                paragraph.paragraph_format.first_line_indent = Cm(-0.55)
                paragraph.paragraph_format.space_after = Pt(2)
                run = paragraph.add_run(f"{index}. ")
                run.bold = True
                add_inline_runs(paragraph, item)
        elif kind == "quote":
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.8)
            add_inline_runs(paragraph, payload)
            for run in paragraph.runs:
                run.italic = True
        elif kind == "code":
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.4)
            paragraph.paragraph_format.space_before = Pt(4)
            paragraph.paragraph_format.space_after = Pt(8)
            p_pr = paragraph._p.get_or_add_pPr()
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), LIGHT)
            p_pr.append(shd)
            for index, line in enumerate(payload.splitlines()):
                run = paragraph.add_run(line)
                run.font.name = "Consolas"
                run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
                run.font.size = Pt(8.4)
                if index < len(payload.splitlines()) - 1:
                    run.add_break()
        elif kind == "img":
            path = (DOC / payload).resolve()
            with Image.open(path) as image:
                width_px, height_px = image.size
            is_screenshot = "screenshots" in payload
            width_cm = 11.6 if is_screenshot else 15.8
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.keep_with_next = True
            paragraph.paragraph_format.space_before = Pt(6)
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.add_run().add_picture(str(path), width=Cm(width_cm))
        elif kind == "table":
            header, rows = payload
            all_rows = [header] + rows
            weights = calculate_weights(all_rows)
            table_width = 16.6
            table = doc.add_table(rows=1, cols=len(header))
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = False
            widths = [max(1.5, table_width * weight) for weight in weights]
            header_cells = table.rows[0].cells
            for index, text in enumerate(header):
                cell = header_cells[index]
                cell.width = Cm(widths[index])
                set_cell_shading(cell, NAVY)
                set_cell_margins(cell)
                paragraph = cell.paragraphs[0]
                paragraph.paragraph_format.space_after = Pt(0)
                add_inline_runs(paragraph, text, size=8.2)
                for run in paragraph.runs:
                    run.bold = True
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            repeat_header(table.rows[0])
            cant_split(table.rows[0])

            for r_index, row in enumerate(rows):
                cells = table.add_row().cells
                cant_split(table.rows[-1])
                for c_index, text in enumerate(row):
                    cell = cells[c_index]
                    cell.width = Cm(widths[c_index])
                    set_cell_margins(cell)
                    if r_index % 2 == 1:
                        set_cell_shading(cell, "F6F8FC")
                    paragraph = cell.paragraphs[0]
                    paragraph.paragraph_format.space_after = Pt(0)
                    paragraph.paragraph_format.line_spacing = 1.0
                    add_inline_runs(paragraph, text, size=7.8)
            doc.add_paragraph().paragraph_format.space_after = Pt(6)

    doc.save(DOCX_OUT)
    print("wrote", DOCX_OUT)


# ---------------------------------------------------------------------------
# 3. PDF rendering
# ---------------------------------------------------------------------------


def register_fonts() -> None:
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    mapping = {
        BODY_FONT: "DejaVuSans.ttf",
        f"{BODY_FONT}-Bold": "DejaVuSans-Bold.ttf",
        f"{BODY_FONT}-Italic": "DejaVuSans-Oblique.ttf",
        f"{BODY_FONT}-BoldItalic": "DejaVuSans-BoldOblique.ttf",
        MONO_FONT: "DejaVuSansMono.ttf",
    }
    for name, filename in mapping.items():
        pdfmetrics.registerFont(TTFont(name, str(font_dir / filename)))
    pdfmetrics.registerFontFamily(
        BODY_FONT,
        normal=BODY_FONT,
        bold=f"{BODY_FONT}-Bold",
        italic=f"{BODY_FONT}-Italic",
        boldItalic=f"{BODY_FONT}-BoldItalic",
    )


def pdf_inline(text: str) -> str:
    text = html.escape(text, quote=False)
    codes: list[str] = []

    def stash(match):
        codes.append(match.group(1))
        return f"\x01{len(codes) - 1}\x02"

    text = re.sub(r"`([^`]+)`", stash, text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    for index, code in enumerate(codes):
        text = text.replace(
            f"\x01{index}\x02",
            f'<font name="{MONO_FONT}" size="8.3">{code}</font>',
        )
    return text


def pdf_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "body": ParagraphStyle(
            "BodyText2",
            parent=base["BodyText"],
            fontName=BODY_FONT,
            fontSize=9.7,
            leading=14.2,
            alignment=TA_JUSTIFY,
            textColor=colors.HexColor("#1A1A1A"),
            spaceAfter=6,
        ),
        "h1": ParagraphStyle(
            "H1x",
            fontName=f"{BODY_FONT}-Bold",
            fontSize=19,
            leading=23,
            textColor=colors.HexColor("#0B2545"),
            spaceBefore=0,
            spaceAfter=12,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2x",
            fontName=f"{BODY_FONT}-Bold",
            fontSize=13.2,
            leading=16.5,
            textColor=colors.HexColor("#0B2545"),
            spaceBefore=14,
            spaceAfter=7,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "H3x",
            fontName=f"{BODY_FONT}-Bold",
            fontSize=10.8,
            leading=14,
            textColor=colors.HexColor("#0B2545"),
            spaceBefore=10,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "caption": ParagraphStyle(
            "Cap",
            fontName=f"{BODY_FONT}-Italic",
            fontSize=8.5,
            leading=11.5,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#5C6B7A"),
            spaceBefore=2,
            spaceAfter=11,
        ),
        "caption_keep": ParagraphStyle(
            "CapKeep",
            fontName=f"{BODY_FONT}-Italic",
            fontSize=8.5,
            leading=11.5,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#5C6B7A"),
            spaceBefore=2,
            spaceAfter=11,
            keepWithNext=True,
        ),
        "cell": ParagraphStyle(
            "Cell",
            fontName=BODY_FONT,
            fontSize=7.6,
            leading=9.3,
            textColor=colors.HexColor("#1A1A1A"),
        ),
        "cellhead": ParagraphStyle(
            "CellHead",
            fontName=f"{BODY_FONT}-Bold",
            fontSize=7.8,
            leading=9.5,
            textColor=colors.white,
        ),
        "code": ParagraphStyle(
            "Code",
            fontName=MONO_FONT,
            fontSize=7.5,
            leading=10,
            textColor=colors.HexColor("#1A1A1A"),
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["BodyText"],
            fontName=BODY_FONT,
            fontSize=9.7,
            leading=13.6,
            alignment=TA_LEFT,
            leftIndent=14,
            bulletIndent=4,
            spaceAfter=3,
        ),
        "quote": ParagraphStyle(
            "Quote",
            parent=base["BodyText"],
            fontName=f"{BODY_FONT}-Italic",
            fontSize=9.5,
            leading=13.5,
            leftIndent=18,
            textColor=colors.HexColor("#334155"),
            spaceAfter=6,
        ),
        "cover_title": ParagraphStyle(
            "CoverTitle",
            fontName=f"{BODY_FONT}-Bold",
            fontSize=30,
            leading=36,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#0B2545"),
            spaceAfter=16,
        ),
        "cover_sub": ParagraphStyle(
            "CoverSub",
            fontName=BODY_FONT,
            fontSize=15,
            leading=21,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#1B3A5C"),
            spaceAfter=18,
        ),
        "cover_meta": ParagraphStyle(
            "CoverMeta",
            fontName=BODY_FONT,
            fontSize=10.5,
            leading=16,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#334155"),
            spaceAfter=3,
        ),
    }


class ReportDoc(BaseDocTemplate):
    def __init__(self, filename: str, **kwargs):
        super().__init__(
            filename,
            pagesize=A4,
            leftMargin=2.2 * cm,
            rightMargin=2.2 * cm,
            topMargin=2.2 * cm,
            bottomMargin=2.0 * cm,
            title="PyBI Studio — Technical Report",
            author="PyBI Studio",
            subject="Business Intelligence and Machine Learning",
            **kwargs,
        )
        frame = Frame(
            self.leftMargin,
            self.bottomMargin,
            self.width,
            self.height,
            id="main",
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        )
        self.addPageTemplates(
            [PageTemplate(id="main", frames=[frame], onPage=self.decorate)]
        )

    def decorate(self, canvas, doc):
        if doc.page == 1:
            return
        canvas.saveState()
        canvas.setFont(BODY_FONT, 7.5)
        canvas.setFillColor(colors.HexColor("#5C6B7A"))
        canvas.drawString(
            self.leftMargin,
            A4[1] - 1.25 * cm,
            "PyBI Studio — Design and Development of a Generic BI and ML Application",
        )
        canvas.drawRightString(A4[0] - self.rightMargin, A4[1] - 1.25 * cm, "Technical Report")
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.setLineWidth(0.4)
        canvas.line(
            self.leftMargin,
            A4[1] - 1.45 * cm,
            A4[0] - self.rightMargin,
            A4[1] - 1.45 * cm,
        )
        canvas.drawCentredString(A4[0] / 2, 1.05 * cm, f"Page {doc.page}")
        canvas.restoreState()

    def afterFlowable(self, flowable):
        level = getattr(flowable, "_toc_level", None)
        if level is None:
            return
        text = getattr(flowable, "_toc_text", "")
        key = f"heading-{self.seq.nextf('heading')}"
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(text, key, level=level, closed=level > 0)


def build_pdf(cover: dict[str, str], body: str) -> None:
    register_fonts()
    styles = pdf_styles()
    story = []

    story.append(Spacer(1, 4.6 * cm))
    story.append(Paragraph(cover.get("TITLE", "PyBI Studio"), styles["cover_title"]))
    story.append(Paragraph(cover.get("SUBTITLE", ""), styles["cover_sub"]))
    story.append(
        HRFlowable(
            width="55%",
            thickness=1.1,
            color=colors.HexColor("#1B6CA8"),
            spaceBefore=4,
            spaceAfter=16,
            hAlign="CENTER",
        )
    )
    story.append(
        Paragraph(
            f"<b>{cover.get('KIND', 'Technical Report')}</b>",
            ParagraphStyle(
                "CoverKind",
                parent=styles["cover_meta"],
                textColor=colors.HexColor("#5C6B7A"),
                fontSize=11.5,
                spaceAfter=54,
            ),
        )
    )
    for label, key in (
        ("Author", "AUTHOR"),
        ("Institution", "INSTITUTION"),
        ("Programme", "PROGRAM"),
        ("Supervisor", "SUPERVISOR"),
        ("Academic year", "YEAR"),
    ):
        story.append(
            Paragraph(
                f"<b>{label}:</b> {html.escape(cover.get(key, ''))}",
                styles["cover_meta"],
            )
        )
    story.append(PageBreak())

    first_h1 = True
    pending_image = None
    for kind, payload in parse_blocks(body):
        if kind not in ("img", "caption") and pending_image is not None:
            story.append(pending_image)
            pending_image = None
        if kind == "h1":
            if not first_h1:
                story.append(PageBreak())
            first_h1 = False
            paragraph = Paragraph(pdf_inline(payload), styles["h1"])
            paragraph._toc_level = 0
            paragraph._toc_text = payload
            story.append(paragraph)
        elif kind == "h2":
            paragraph = Paragraph(pdf_inline(payload), styles["h2"])
            paragraph._toc_level = 1
            paragraph._toc_text = payload
            story.append(paragraph)
        elif kind == "h3":
            story.append(Paragraph(pdf_inline(payload), styles["h3"]))
        elif kind == "p":
            story.append(Paragraph(pdf_inline(payload), styles["body"]))
        elif kind == "caption":
            style = (
                styles["caption_keep"]
                if payload.startswith("Table ")
                else styles["caption"]
            )
            caption_flowable = Paragraph(pdf_inline(payload), style)
            if pending_image is not None and payload.startswith("Figure "):
                story.append(KeepTogether([pending_image, caption_flowable]))
                pending_image = None
            else:
                if pending_image is not None:
                    story.append(pending_image)
                    pending_image = None
                story.append(caption_flowable)
        elif kind == "bullets":
            for level, item in payload:
                style = ParagraphStyle(
                    f"Bullet{level}",
                    parent=styles["bullet"],
                    leftIndent=14 + level * 16,
                    bulletIndent=4 + level * 16,
                )
                story.append(
                    Paragraph(
                        pdf_inline(item),
                        style,
                        bulletText="•" if level == 0 else "–",
                    )
                )
        elif kind == "numbered":
            for index, item in enumerate(payload, 1):
                style = ParagraphStyle(
                    f"Num{index}",
                    parent=styles["bullet"],
                    leftIndent=20,
                    bulletIndent=4,
                )
                story.append(
                    Paragraph(pdf_inline(item), style, bulletText=f"{index}.")
                )
        elif kind == "quote":
            story.append(Paragraph(pdf_inline(payload), styles["quote"]))
        elif kind == "code":
            pre = Preformatted(payload, styles["code"])
            box = RLTable([[pre]], colWidths=[self_width()])
            box.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F3F6FB")),
                        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                        ("LEFTPADDING", (0, 0), (-1, -1), 8),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(box)
            story.append(Spacer(1, 6))
        elif kind == "img":
            path = (DOC / payload).resolve()
            with Image.open(path) as image:
                width_px, height_px = image.size
            max_w = 16.2 * cm
            max_h = 20.0 * cm
            ratio = min(max_w / width_px, max_h / height_px)
            pending_image = RLImage(
                str(path), width=width_px * ratio, height=height_px * ratio
            )
        elif kind == "table":
            header, rows = payload
            all_rows = [header] + rows
            weights = calculate_weights(all_rows)
            total = 17.0 * cm
            widths = [max(1.7 * cm, total * weight) for weight in weights]
            scale = total / sum(widths)
            widths = [width * scale for width in widths]
            data = [
                [Paragraph(pdf_inline(cell), styles["cellhead"]) for cell in header]
            ]
            for row in rows:
                data.append(
                    [Paragraph(pdf_inline(cell), styles["cell"]) for cell in row]
                )
            table = RLTable(data, colWidths=widths, repeatRows=1, hAlign="CENTER")
            style_commands = [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B2545")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
            for index in range(1, len(data)):
                if index % 2 == 0:
                    style_commands.append(
                        (
                            "BACKGROUND",
                            (0, index),
                            (-1, index),
                            colors.HexColor("#F6F8FC"),
                        )
                    )
            table.setStyle(TableStyle(style_commands))
            story.append(table)
            story.append(Spacer(1, 8))

    if pending_image is not None:
        story.append(pending_image)
        pending_image = None

    doc = ReportDoc(str(PDF_OUT))
    doc.build(story)
    print("wrote", PDF_OUT)


def self_width() -> float:
    return A4[0] - 4.4 * cm


if __name__ == "__main__":
    cover, body = assemble()
    build_docx(cover, body)
    build_pdf(cover, body)
    print("done")
