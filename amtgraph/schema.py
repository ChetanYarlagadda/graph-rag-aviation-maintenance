"""Pydantic schema of the knowledge-graph extraction, entity normalisation and triple validation."""

from __future__ import annotations

import re
from enum import Enum

from pydantic import BaseModel, Field, field_validator

MAX_TRIPLES = 6


class EntityType(str, Enum):
    system = "system"
    component = "component"
    procedure = "procedure"
    hazard = "hazard"
    tool = "tool"
    inspection = "inspection"
    material = "material"


class Relation(str, Enum):
    PART_OF = "PART_OF"
    CONNECTED_TO = "CONNECTED_TO"
    POWERED_BY = "POWERED_BY"
    CONTROLS = "CONTROLS"
    USES_MATERIAL = "USES_MATERIAL"
    PROCEDURE_FOR = "PROCEDURE_FOR"
    INSPECTION_OF = "INSPECTION_OF"
    REQUIRES_TOOL = "REQUIRES_TOOL"
    CAUSES = "CAUSES"
    PREVENTS = "PREVENTS"


# Allowed (head types, tail types) per relation; None = any type.
DOMAIN_RANGE: dict[Relation, tuple[set[EntityType] | None, set[EntityType] | None]] = {
    Relation.PART_OF: ({EntityType.component, EntityType.system, EntityType.material}, {EntityType.component, EntityType.system}),
    Relation.CONNECTED_TO: ({EntityType.component, EntityType.system}, {EntityType.component, EntityType.system}),
    Relation.POWERED_BY: ({EntityType.component, EntityType.system}, {EntityType.component, EntityType.system, EntityType.material}),
    Relation.CONTROLS: ({EntityType.component, EntityType.system}, None),
    Relation.USES_MATERIAL: (None, {EntityType.material}),
    Relation.PROCEDURE_FOR: ({EntityType.procedure, EntityType.inspection}, None),
    Relation.INSPECTION_OF: ({EntityType.inspection, EntityType.procedure}, None),
    Relation.REQUIRES_TOOL: ({EntityType.procedure, EntityType.inspection}, {EntityType.tool}),
    Relation.CAUSES: (None, {EntityType.hazard}),
    Relation.PREVENTS: (None, {EntityType.hazard}),
}

STOP_ENTITIES = {"system", "aircraft", "airplane", "fluid", "pressure", "unit", "part", "component", "line", "it", "they",
                 "this", "force", "power", "area", "type", "operation", "maintenance", "manufacturer", "technician"}
_ARTICLES = re.compile(r"^(?:the|a|an|this|these|those|each|all|any|its|their)\s+")
_KEEP_S = ("ss", "us", "is", "sis", "ics", "gas")


def singular(word: str) -> str:
    """Crude English singular for nouns of this domain (valves -> valve, assemblies -> assembly)."""
    if len(word) <= 3 or word.endswith(_KEEP_S):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "sses", "zes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("'s"):
        return word[:-1]
    return word


def tokens(text: str) -> list[str]:
    """Lower-case word tokens (letters, digits, internal hyphens and slashes), each made singular."""
    return [singular(t) for t in re.findall(r"[a-z0-9]+(?:[-/][a-z0-9]+)*", text.lower())]


def normalize_entity(name: str) -> str:
    """Canonical entity key: lower case, no leading article, punctuation removed, singular tokens."""
    s = name.lower().strip()
    s = re.sub(r"\(.*?\)", " ", s)
    s = _ARTICLES.sub("", s.strip())
    return " ".join(tokens(s))


class Triple(BaseModel):
    head: str = Field(min_length=2, max_length=60)
    head_type: EntityType
    relation: Relation
    tail: str = Field(min_length=2, max_length=60)
    tail_type: EntityType

    @field_validator("head", "tail")
    @classmethod
    def short_phrase(cls, v: str) -> str:
        v = v.strip()
        if not 1 <= len(v.split()) <= 6:
            raise ValueError("entity names must be 1-6 words")
        return v


class Extraction(BaseModel):
    triples: list[Triple] = Field(default_factory=list, max_length=MAX_TRIPLES)


def extraction_json_schema() -> dict:
    """Compact JSON schema passed to the LLM: a list of 5-string arrays [head, head_type, relation, tail, tail_type].

    Arrays instead of keyed objects roughly halve the generated tokens; the Pydantic models validate each item.
    """
    item = {"type": "array", "items": {"type": "string"}, "minItems": 5, "maxItems": 5}
    return {"type": "object", "properties": {"triples": {"type": "array", "items": item, "maxItems": MAX_TRIPLES}},
            "required": ["triples"]}


def triple_from_list(item: list) -> Triple:
    """Pydantic Triple from a [head, head_type, relation, tail, tail_type] array (raises ValidationError)."""
    keys = ("head", "head_type", "relation", "tail", "tail_type")
    if not isinstance(item, list) or len(item) != 5:
        return Triple.model_validate({})
    return Triple.model_validate(dict(zip(keys, (str(x).strip() for x in item))))


def check_triple(t: Triple, chunk_text: str) -> str | None:
    """Reason a schema-valid triple is rejected, or None if it is kept.

    Rejected: an endpoint that normalises to nothing or to a generic word, a self-loop, a head or tail type outside
    the relation's domain or range, or an endpoint whose tokens do not all occur in the source chunk (not grounded).
    """
    h, tl = normalize_entity(t.head), normalize_entity(t.tail)
    if not h or not tl or h in STOP_ENTITIES or tl in STOP_ENTITIES:
        return "generic_entity"
    if h == tl:
        return "self_loop"
    dom, rng = DOMAIN_RANGE[t.relation]
    if (dom is not None and t.head_type not in dom) or (rng is not None and t.tail_type not in rng):
        return "type_mismatch"
    chunk_tokens = set(tokens(chunk_text))
    if not set(h.split()) <= chunk_tokens or not set(tl.split()) <= chunk_tokens:
        return "not_grounded"
    return None
