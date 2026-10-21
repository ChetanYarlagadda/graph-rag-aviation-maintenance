"""Section-aware, sentence-aligned chunks with a contextual header (chapter > section path)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from amtgraph.pdfparse import Unit

TARGET_WORDS = 180
MIN_SECTION_WORDS = 40
ABBREV = re.compile(r"(?:\b(?:e\.g|i\.e|etc|Fig|No|vs|approx|Inc|U\.S|Ref|Para|min|max|Vol|ft|in|lb|oz)\.|\b[A-Z]\.)$")
SENT_SPLIT = re.compile(r"(?<=[.!?:])\s+(?=[\"'(\[]?[A-Z0-9-])")


@dataclass
class Section:
    chapter: int
    path: list[str]
    body: list[str] = field(default_factory=list)
    captions: list[str] = field(default_factory=list)
    pages: list[str] = field(default_factory=list)

    def words(self) -> int:
        return sum(len(t.split()) for t in self.body + self.captions)


@dataclass
class Chunk:
    chunk_id: str
    chapter: int
    section: str  # " > "-joined section path
    pages: str  # printed page range, e.g. "12-11..12-12"
    text: str
    header: str  # e.g. "Hydraulic & Pneumatic Power Systems > Hydraulic System Components > Reservoirs"

    def indexed_text(self) -> str:
        """Text that is embedded and indexed: the contextual header line, then the chunk text."""
        return f"{self.header}\n{self.text}"

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def split_sentences(text: str) -> list[str]:
    """Split on sentence punctuation followed by a capital, without splitting after common abbreviations."""
    parts = SENT_SPLIT.split(text)
    out: list[str] = []
    for p in parts:
        if out and ABBREV.search(out[-1]):
            out[-1] = f"{out[-1]} {p}"
        else:
            out.append(p)
    return [s.strip() for s in out if s.strip()]


def build_sections(units: list[Unit]) -> list[Section]:
    """Group units under their heading path; a heading of level L replaces the path from level L down."""
    sections: list[Section] = []
    path: list[str] = []
    cur: Section | None = None
    for u in units:
        if u.kind == "heading":
            path = path[: u.level - 1] + [u.text]
            cur = Section(u.chapter, list(path))
            sections.append(cur)
            continue
        if cur is None or cur.chapter != u.chapter:
            path = []
            cur = Section(u.chapter, ["Introduction"])
            sections.append(cur)
        (cur.captions if u.kind == "caption" else cur.body).append(u.text)
        if u.page_label and u.page_label not in cur.pages:
            cur.pages.append(u.page_label)
    return sections


def merge_small(sections: list[Section], min_words: int = MIN_SECTION_WORDS) -> list[Section]:
    """Fold a section with fewer than ``min_words`` words into the next section of the same chapter."""
    out: list[Section] = []
    carry: Section | None = None
    for s in sections:
        if carry is not None:
            if carry.chapter == s.chapter:
                s = Section(s.chapter, s.path, carry.body + s.body, carry.captions + s.captions,
                            carry.pages + [p for p in s.pages if p not in carry.pages])
            else:
                out.append(carry)
            carry = None
        if s.words() < min_words:
            carry = s
        else:
            out.append(s)
    if carry is not None:
        if out and out[-1].chapter == carry.chapter:
            out[-1].body += carry.body
            out[-1].captions += carry.captions
        else:
            out.append(carry)
    return [s for s in out if s.words() > 0]


def chunk_sections(sections: list[Section], chapter_titles: dict[int, str], target: int = TARGET_WORDS) -> list[Chunk]:
    """Split each section into ~``target``-word chunks of whole sentences, balanced in length within the section.

    Figure captions are appended after the section's body text.
    """
    chunks: list[Chunk] = []
    counters: dict[int, int] = {}
    for s in sections:
        sents = [x for t in s.body for x in split_sentences(t)] + s.captions
        total = sum(len(x.split()) for x in sents)
        n = max(1, round(total / target))
        goal = math.ceil(total / n)
        groups: list[list[str]] = [[]]
        words = 0
        for sent in sents:
            if words >= goal and len(groups) < n:
                groups.append([])
                words = 0
            groups[-1].append(sent)
            words += len(sent.split())
        header = " > ".join([chapter_titles.get(s.chapter, f"Chapter {s.chapter}")] + s.path)
        pages = f"{s.pages[0]}..{s.pages[-1]}" if len(s.pages) > 1 else (s.pages[0] if s.pages else "")
        for g in groups:
            if not g:
                continue
            counters[s.chapter] = counters.get(s.chapter, 0) + 1
            chunks.append(Chunk(f"{s.chapter}-{counters[s.chapter]:03d}", s.chapter, " > ".join(s.path), pages,
                                " ".join(g), header))
    return chunks
