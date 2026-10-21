"""Download the handbook (once), parse the selected chapters and chunk them."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import requests

from amtgraph.chunking import TARGET_WORDS, Chunk, build_sections, chunk_sections, merge_small
from amtgraph.pdfparse import ParseReport, chapter_titles, parse_chapters

HANDBOOK_URL = ("https://www.faa.gov/regulations_policies/handbooks_manuals/aviation/"
                "FAA-H-8083-31B_Aviation_Maintenance_Technician_Handbook.pdf")
HANDBOOK_FILE = "FAA-H-8083-31B_Aviation_Maintenance_Technician_Handbook.pdf"
HANDBOOK_SHA256 = "e5adb2696b545344b42bf7bf93c113ea94ff1456e8f8f772a6b6b02e243c4f13"
CHAPTERS = [12, 13]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_handbook(raw_dir: Path) -> Path:
    """Download FAA-H-8083-31B (112 MB) into ``raw_dir`` unless present, and check its SHA-256."""
    path = raw_dir / HANDBOOK_FILE
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        with requests.get(HANDBOOK_URL, stream=True, timeout=120, headers={"User-Agent": "Mozilla/5.0"}) as r:
            r.raise_for_status()
            tmp = path.with_suffix(".part")
            with open(tmp, "wb") as f:
                for block in r.iter_content(1 << 20):
                    f.write(block)
            tmp.replace(path)
    digest = sha256_file(path)
    if digest != HANDBOOK_SHA256:
        raise RuntimeError(f"unexpected handbook checksum {digest}; the FAA may have published a new revision")
    return path


def load_corpus(pdf_path: Path, cache_dir: Path, chapters: list[int] = CHAPTERS,
                target_words: int = TARGET_WORDS) -> tuple[list[Chunk], dict]:
    """Chunks of the selected chapters plus a parse report (cached as JSON under a key of the settings)."""
    key = hashlib.sha1(json.dumps({"sha": HANDBOOK_SHA256, "ch": chapters, "target": target_words, "v": 5}).encode()).hexdigest()[:10]
    path = cache_dir / f"corpus__{key}.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        return [Chunk(**c) for c in d["chunks"]], d["report"]
    units, report = parse_chapters(pdf_path, chapters)
    titles = chapter_titles(pdf_path)
    sections = merge_small(build_sections(units))
    chunks = chunk_sections(sections, titles, target_words)
    rep = asdict(report) if isinstance(report, ParseReport) else dict(report)
    rep["chapter_titles"] = {c: titles[c] for c in chapters}
    rep["n_sections"] = len(sections)
    rep["n_chunks"] = len(chunks)
    rep["body_words"] = sum(c.n_words for c in chunks)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"chunks": [asdict(c) for c in chunks], "report": rep}, indent=1), encoding="utf-8")
    return chunks, rep
