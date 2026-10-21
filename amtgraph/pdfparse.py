"""Parse handbook chapters from the FAA PDF into headings, body paragraphs, figure captions and tables.

The handbook is a two-column InDesign layout. Body text is set in Times 10 pt, headings in bold sans or bold-italic
serif at 10-11 pt, figure callouts in small Helvetica. Each text line is classified by its font, so figure callouts
and page footers are dropped and headings give every paragraph its section path. Tables are detected with PyMuPDF's
table finder and kept only if they pass a fill-quality filter (in the Airframe systems chapters every detected grid is
a line drawing). A page with almost no extractable text but large images is sent to OCR when Tesseract is available.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

FOOTER_RE = re.compile(r"^\d{1,2}-\d{1,3}$")
CAPTION_RE = re.compile(r"^Figure\s+\d{1,2}-\d{1,3}")
COLUMN_EDGES = (54.0, 303.0)  # x of the left edge of the two text columns (pt)
CHAR_MAP = {"•": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "—": " - ",
            "–": "-", "⁄": "/", "®": "", "™": "", "ﬁ": "fi", "ﬂ": "fl"}


@dataclass
class Unit:
    """One paragraph-level piece of text in reading order."""

    chapter: int
    pdf_page: int  # 1-based page in the PDF
    page_label: str  # printed page number, e.g. "12-11"
    kind: str  # heading | body | caption | table
    text: str
    level: int = 0  # heading level 1-3


@dataclass
class ParseReport:
    chapters: dict[int, tuple[int, int]]  # chapter -> (first, last) PDF page, 1-based
    n_pages: int = 0
    units_by_kind: dict[str, int] = field(default_factory=dict)
    toc_headings: int = 0
    toc_headings_found: int = 0
    toc_missing: list[str] = field(default_factory=list)
    table_candidates: int = 0
    tables_kept: int = 0
    ocr_pages: list[int] = field(default_factory=list)
    ocr_needed_unavailable: list[int] = field(default_factory=list)
    headings_not_in_outline: list[str] = field(default_factory=list)


def clean_text(s: str) -> str:
    """Normalise typographic characters and whitespace."""
    for a, b in CHAR_MAP.items():
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s).strip()


def norm_title(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", clean_text(s).lower()).strip()


def join_lines(lines: list[str]) -> str:
    """Join the lines of one paragraph: soft hyphens are removed, hard hyphens at a line end are kept without a space."""
    out = ""
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if out.endswith("­"):
            out = out[:-1] + ln
        elif out.endswith("-") and not out.endswith(" -"):
            out += ln
        else:
            out = f"{out} {ln}" if out else ln
    return out.replace("­", "")


def chapter_titles(pdf_path: Path) -> dict[int, str]:
    """Chapter number -> title (the outline entry that follows 'Chapter N')."""
    toc = pymupdf.open(str(pdf_path)).get_toc()
    out = {}
    for i, (_lvl, title, _page) in enumerate(toc[:-1]):
        m = re.fullmatch(r"Chapter\s+(\d+)", title.strip())
        if m:
            out[int(m.group(1))] = clean_text(toc[i + 1][1])
    return out


def chapter_ranges(doc: pymupdf.Document) -> dict[int, tuple[int, int]]:
    """Chapter number -> (first, last) 1-based PDF page, from the PDF outline entries 'Chapter N'."""
    starts = []
    for _lvl, title, page in doc.get_toc():
        m = re.fullmatch(r"Chapter\s+(\d+)", title.strip())
        if m:
            starts.append((int(m.group(1)), page))
    starts.sort(key=lambda x: x[1])
    out = {}
    for i, (ch, p) in enumerate(starts):
        end = starts[i + 1][1] - 1 if i + 1 < len(starts) else doc.page_count
        out[ch] = (p, end)
    return out


def heading_level(font: str, size: float) -> int:
    """Heading level from the line font, 0 if the line is not a heading."""
    if "Bold" not in font or size < 9.8 or size > 13:
        return 0
    if font.startswith("Arial-Bold"):
        return 1
    if font.startswith("Helvetica-Bold") and size >= 9.8:
        return 2
    if font.startswith("TimesNewRomanPS-BoldItal") and size >= 10.8:
        return 3
    return 0


def is_body_font(font: str, size: float) -> bool:
    return ("Times" in font) and 9.5 <= size <= 10.6


def _table_units(page: pymupdf.Page, chapter: int, label: str) -> tuple[list[Unit], list[pymupdf.Rect], int]:
    """Tables that pass the quality filter (>= 3 rows x 2 columns, >= 75% of cells filled, no figure caption inside,
    mean cell >= 3 characters)."""
    units, rects, n = [], [], 0
    for t in page.find_tables().tables:
        n += 1
        rows = t.extract()
        cells = [c for r in rows for c in r]
        filled = [c for c in cells if c not in (None, "")]
        if t.row_count < 3 or t.col_count < 2 or not cells or len(filled) / len(cells) < 0.75:
            continue
        if any("Figure" in str(c) for c in filled):
            continue
        if sum(len(str(c)) for c in filled) / len(filled) < 3:
            continue
        header = [clean_text(str(c or "")) for c in rows[0]]
        lines = []
        for r in rows[1:]:
            vals = [clean_text(str(c or "")) for c in r]
            lines.append("; ".join(f"{h}: {v}" if h else v for h, v in zip(header, vals) if v))
        units.append(Unit(chapter, page.number + 1, label, "table", "Table: " + " | ".join(header) + ". " + ". ".join(lines)))
        rects.append(pymupdf.Rect(t.bbox))
    return units, rects, n


def _ocr_text(page: pymupdf.Page) -> str | None:
    """OCR a page through PyMuPDF + Tesseract, or None when Tesseract is not installed."""
    try:
        tp = page.get_textpage_ocr(full=True, dpi=200)
    except Exception:  # Tesseract missing or failing
        return None
    return page.get_text(textpage=tp)


def parse_page(page: pymupdf.Page, chapter: int, report: ParseReport) -> list[Unit]:
    """Classify every text line of one page and return its units in reading order."""
    width, height = page.rect.width, page.rect.height
    mid = width / 2
    label = ""
    table_units, table_rects, n_cand = _table_units(page, chapter, "")
    report.table_candidates += n_cand
    placed: list[tuple[int, float, int, Unit]] = []  # (column, y, sequence, unit)
    seq = 0
    d = page.get_text("dict")
    for block in d["blocks"]:
        if block["type"] != 0:
            continue
        lines = []
        for ln in block["lines"]:
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in ln["spans"])
            lines.append((text, spans[0]["font"], spans[0]["size"], ln["bbox"]))
        if not lines:
            continue
        first = clean_text(lines[0][0])
        x0, y0 = block["bbox"][0], block["bbox"][1]
        col = 0 if x0 < mid - 10 else 1
        if FOOTER_RE.fullmatch(first) and y0 > height - 70:
            label = first
            continue
        if CAPTION_RE.match(first):
            placed.append((col, y0, seq, Unit(chapter, page.number + 1, "", "caption", clean_text(join_lines([t for t, *_ in lines])))))
            seq += 1
            continue
        if any(pymupdf.Rect(block["bbox"]).intersects(r) for r in table_rects):
            continue
        body: list[str] = []
        body_pos = [col, y0]
        prev_heading: Unit | None = None

        def flush() -> None:
            nonlocal seq
            if body:
                placed.append((body_pos[0], body_pos[1], seq, Unit(chapter, page.number + 1, "", "body", clean_text(join_lines(body)))))
                seq += 1
                body.clear()

        for text, font, size, bbox in lines:
            lcol = 0 if bbox[0] < mid - 10 else 1
            lvl = heading_level(font, size)
            words = len(text.split())
            at_edge = abs(bbox[0] - COLUMN_EDGES[lcol]) < 12
            if lvl and words <= 12 and not CAPTION_RE.match(text.strip()) and at_edge:
                flush()
                if prev_heading is not None and prev_heading.level == lvl:  # heading wrapped onto a second line
                    prev_heading.text = clean_text(f"{prev_heading.text} {text}")
                else:
                    prev_heading = Unit(chapter, page.number + 1, "", "heading", clean_text(text), lvl)
                    placed.append((lcol, bbox[1], seq, prev_heading))
                    seq += 1
                continue
            prev_heading = None
            if is_body_font(font, size):
                if body and lcol != body_pos[0]:
                    flush()
                if not body:
                    body_pos[:] = [lcol, bbox[1]]
                body.append(text)
        flush()
    placed.sort(key=lambda x: (x[0], x[1], x[2]))
    units = [u for *_, u in placed]
    if len(page.get_text().split()) < 20:
        img_area = sum(pymupdf.Rect(b["bbox"]).get_area() for b in d["blocks"] if b["type"] == 1)
        if img_area > 0.3 * width * height:
            txt = _ocr_text(page)
            if txt is None:
                report.ocr_needed_unavailable.append(page.number + 1)
            else:
                report.ocr_pages.append(page.number + 1)
                units.append(Unit(chapter, page.number + 1, "", "body", clean_text(txt)))
    units += table_units
    report.tables_kept += len(table_units)
    for u in units:
        u.page_label = label
    return units


def parse_chapters(pdf_path: Path, chapters: list[int]) -> tuple[list[Unit], ParseReport]:
    """Parse the given chapters; the report compares detected headings with the PDF outline."""
    doc = pymupdf.open(str(pdf_path))
    ranges = chapter_ranges(doc)
    report = ParseReport({c: ranges[c] for c in chapters})
    units: list[Unit] = []
    for ch in chapters:
        first, last = ranges[ch]
        for p in range(first - 1, last):
            units += parse_page(doc[p], ch, report)
            report.n_pages += 1
    # validation: outline headings of these chapters that the font-based detector found
    toc, skip_next = [], False
    for _lvl, title, page in doc.get_toc():
        if not any(a <= page <= b for a, b in report.chapters.values()):
            continue
        if re.fullmatch(r"Chapter\s+\d+", title.strip()):
            skip_next = True  # the next outline entry is the chapter title, set in display type
            continue
        if skip_next:
            skip_next = False
            continue
        toc.append(title.strip())
    outline = {norm_title(t) for t in toc}
    found = {norm_title(u.text) for u in units if u.kind == "heading"}
    report.toc_headings = len(toc)
    report.toc_missing = [t for t in toc if norm_title(t) not in found]
    report.toc_headings_found = report.toc_headings - len(report.toc_missing)
    # a bold line that is not in the outline (e.g. lettering inside a figure) is not a heading: drop it
    report.headings_not_in_outline = [u.text for u in units if u.kind == "heading" and norm_title(u.text) not in outline]
    units = [u for u in units if u.kind != "heading" or norm_title(u.text) in outline]
    for u in units:
        report.units_by_kind[u.kind] = report.units_by_kind.get(u.kind, 0) + 1
    return units, report
