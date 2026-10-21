"""LLM extraction of (head, relation, tail) triples from windows of handbook chunks, validated with the Pydantic schema.

A window is two consecutive chunks of the corpus. Each triple is attributed to the chunk(s) of its window that
mention both of its entities (or, failing that, either entity).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from pydantic import ValidationError

from amtgraph.chunking import Chunk
from amtgraph.llm import ChatModel
from amtgraph.schema import (MAX_TRIPLES, Extraction, Triple, check_triple, extraction_json_schema, normalize_entity, tokens,
                             triple_from_list)

EXTRACT_MAX_TOKENS = 300

EXTRACT_SYSTEM = f"""You build a knowledge graph from an aircraft maintenance handbook.
From the passage, extract up to {MAX_TRIPLES} triples for the most important facts it states, each as
[head, head_type, relation, tail, tail_type].

Entities are short noun phrases (1-5 words) copied from the passage, singular, without articles.
Entity types: system (a complete aircraft system), component (a part, unit or assembly), procedure (a maintenance
action), hazard (a failure mode, damage or danger), tool (equipment a technician uses), inspection (a check or
test), material (a fluid, gas or material).

Relations, always written head -> tail:
- PART_OF: component -> the system or component it belongs to
- CONNECTED_TO: component -> component it sends fluid, pressure or a signal to
- POWERED_BY: component -> what operates, drives or actuates it
- CONTROLS: component -> what it regulates
- USES_MATERIAL: component or system -> material it contains or is serviced with
- PROCEDURE_FOR: procedure -> component or system it is performed on
- INSPECTION_OF: inspection -> component or system it checks
- REQUIRES_TOOL: procedure or inspection -> tool it uses
- CAUSES: anything -> hazard it leads to
- PREVENTS: anything -> hazard it protects against

Only extract facts stated in the passage. Prefer specific entities over generic words like "system" or "fluid".
Examples:
["shuttle valve", "component", "PART_OF", "emergency brake system", "system"]
["tire pressure check", "inspection", "INSPECTION_OF", "tire", "component"]
["bleeding the brakes", "procedure", "PROCEDURE_FOR", "brake system", "system"]"""


@dataclass
class WindowExtraction:
    window_id: str
    chunk_ids: list[str]
    kept: list[tuple[Triple, list[str]]] = field(default_factory=list)  # (triple, provenance chunk ids)
    rejected: list[tuple[list, str]] = field(default_factory=list)  # (raw item, reason)
    type_mismatch: list[tuple[Triple, list[str]]] = field(default_factory=list)  # grounded but outside domain/range
    parse_ok: bool = True
    latency_s: float = 0.0
    cached: bool = False
    output_tokens: int | None = None


def extraction_windows(chunks: list[Chunk], size: int = 2, every: int = 3) -> list[list[Chunk]]:
    """Systematic sample of extraction windows: consecutive chunks grouped by ``size``, every ``every``-th group kept."""
    groups = [chunks[i:i + size] for i in range(0, len(chunks), size)]
    return [g for i, g in enumerate(groups) if i % every == 0]


def extraction_messages(window: list[Chunk]) -> list[dict]:
    passage = "\n\n".join(f"[{c.header}]\n{c.text}" for c in window)
    return [{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": f"Passage:\n{passage}"}]


def provenance(t: Triple, window: list[Chunk]) -> list[str]:
    """Chunks of the window that mention both entities of the triple, else those that mention either."""
    h, tl = set(normalize_entity(t.head).split()), set(normalize_entity(t.tail).split())
    toks = {c.chunk_id: set(tokens(c.indexed_text())) for c in window}
    both = [cid for cid, ts in toks.items() if h <= ts and tl <= ts]
    return both or [cid for cid, ts in toks.items() if h <= ts or tl <= ts]


def parse_extraction(text: str, window: list[Chunk]) -> WindowExtraction:
    """Validate a raw JSON reply item by item; invalid or ungrounded triples are kept aside with a reason."""
    out = WindowExtraction("+".join(c.chunk_id for c in window), [c.chunk_id for c in window])
    try:
        raw = json.loads(text)
        items = raw.get("triples", []) if isinstance(raw, dict) else []
    except json.JSONDecodeError:
        out.parse_ok = False
        return out
    full_text = "\n".join(c.indexed_text() for c in window)
    for item in items[:MAX_TRIPLES]:
        try:
            t = triple_from_list(item)
        except ValidationError:
            out.rejected.append((item, "schema"))
            continue
        reason = check_triple(t, full_text)
        if reason == "type_mismatch":
            out.type_mismatch.append((t, provenance(t, window)))
        if reason:
            out.rejected.append((item, reason))
        else:
            out.kept.append((t, provenance(t, window)))
    Extraction(triples=[t for t, _ in out.kept])  # final schema check of the kept list
    return out


def extract_window(llm: ChatModel, window: list[Chunk]) -> WindowExtraction:
    """One LLM call per window (cached by the CachedChat wrapper), then validation."""
    reply = llm.chat(extraction_messages(window), extraction_json_schema(), EXTRACT_MAX_TOKENS)
    out = parse_extraction(reply.text, window)
    out.latency_s, out.cached, out.output_tokens = reply.latency_s, reply.cached, reply.output_tokens
    return out
