"""Reference questions with gold evidence located in the chunked corpus by verbatim quotes."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from amtgraph.chunking import Chunk


@dataclass
class Question:
    qid: str
    hops: str  # single | multi
    kind: str  # lookup | bridge | compound
    question: str
    reference_answer: str
    key_terms: list[list[str]]
    evidence: list[list[str]]  # pieces -> alternative verbatim quotes
    gold: list[set[str]] = field(default_factory=list)  # pieces -> chunk ids that contain one of the quotes

    @property
    def gold_chunks(self) -> set[str]:
        return set().union(*self.gold) if self.gold else set()

    @property
    def chapters(self) -> set[int]:
        return {int(c.split("-")[0]) for c in self.gold_chunks}


def norm_text(s: str) -> str:
    """Lower case, typographic quotes and dashes unified, whitespace collapsed."""
    s = s.lower().replace("’", "'").replace("“", '"').replace("”", '"').replace("–", "-")
    return re.sub(r"\s+", " ", s).strip()


def locate_evidence(questions: list[Question], chunks: list[Chunk]) -> list[str]:
    """Fill ``gold`` for every question; returns a list of problems (unmatched quotes, collapsible multi-hop items)."""
    texts = {c.chunk_id: norm_text(c.text) for c in chunks}
    problems = []
    for q in questions:
        q.gold = []
        for piece in q.evidence:
            hit = {cid for cid, t in texts.items() for quote in piece if norm_text(quote) in t}
            for quote in piece:
                if not any(norm_text(quote) in t for t in texts.values()):
                    problems.append(f"{q.qid}: quote not found: {quote!r}")
            q.gold.append(hit)
        if q.hops == "multi":
            if len(q.gold) != 2:
                problems.append(f"{q.qid}: multi-hop question needs 2 evidence pieces")
            elif q.gold[0] & q.gold[1]:
                problems.append(f"{q.qid}: one chunk satisfies both pieces {sorted(q.gold[0] & q.gold[1])}")
    return problems


def load_questions(path: Path) -> list[Question]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return [Question(**{k: v for k, v in q.items() if k in Question.__dataclass_fields__}) for q in d["questions"]]
