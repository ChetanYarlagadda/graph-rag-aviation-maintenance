"""Knowledge graph from validated triples (NetworkX), entity linking over all chunks, and graph retrieval.

The graph has one node per canonical entity. Relation edges come from the LLM triples; every chunk is linked to the
entities whose names (or acronyms) it mentions, by exact token matching, so the graph reaches chunks the LLM never
read. Retrieval: link the question to entities, expand k hops along relation edges, and score each chunk by the
IDF-weighted entities it mentions.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from amtgraph.chunking import Chunk
from amtgraph.retrieval import rrf
from amtgraph.schema import STOP_ENTITIES, EntityType, Triple, normalize_entity, tokens

ACRONYM_RE = re.compile(r"((?:[A-Za-z][\w-]*\s+){1,6}?)\(([A-Z]{2,6})s?\)")


@dataclass
class Entity:
    key: str
    names: Counter = field(default_factory=Counter)
    types: Counter = field(default_factory=Counter)
    aliases: set[str] = field(default_factory=set)

    @property
    def name(self) -> str:
        return self.names.most_common(1)[0][0]

    @property
    def type(self) -> str:
        return self.types.most_common(1)[0][0] if self.types else "component"


@dataclass
class Edge:
    head: str
    relation: str
    tail: str
    chunks: list[str]


def find_acronyms(texts: list[str]) -> dict[str, str]:
    """Acronym -> normalised long form, from patterns like 'engine-driven pump (EDP)' in the corpus.

    The long form is the shortest run of preceding words whose initials (split on spaces, or on spaces and hyphens)
    spell the acronym.
    """
    out: dict[str, str] = {}
    for text in texts:
        for m in ACRONYM_RE.finditer(text):
            words, acro = m.group(1).split(), m.group(2)
            for n in range(1, len(words) + 1):
                cand = words[-n:]
                init_space = "".join(w[0] for w in cand).upper()
                init_hyph = "".join(p[0] for w in cand for p in w.split("-") if p).upper()
                if acro in (init_space, init_hyph):
                    out.setdefault(acro.lower(), normalize_entity(" ".join(cand)))
                    break
    return out


class KnowledgeGraph:
    """Entities, relation edges and chunk mentions; ``G`` is the undirected NetworkX view used for traversal."""

    def __init__(self, triples: list[tuple[Triple, list[str]]], chunks: list[Chunk], acronyms: dict[str, str],
                 edge_mode: str = "llm") -> None:
        self.chunks = chunks
        self.row = {c.chunk_id: i for i, c in enumerate(chunks)}
        self.acronyms = acronyms
        self.entities: dict[str, Entity] = {}
        self.edges: list[Edge] = []
        for t, prov in triples:
            h, tl = self._canonical(t.head), self._canonical(t.tail)
            if not h or not tl or h == tl or h in STOP_ENTITIES or tl in STOP_ENTITIES:
                continue
            for key, surface, typ in ((h, t.head, t.head_type), (tl, t.tail, t.tail_type)):
                e = self.entities.setdefault(key, Entity(key))
                e.names[surface.strip().lower()] += 1
                e.types[typ.value if isinstance(typ, EntityType) else str(typ)] += 1
            self.edges.append(Edge(h, t.relation.value, tl, list(prov)))
        for acro, long in acronyms.items():
            if long in self.entities:
                self.entities[long].aliases.add(acro)
        self.mentions = self._link_mentions()
        self.df = {k: len(v) for k, v in self.mentions.items()}
        n = len(chunks)
        self.idf = {k: math.log((n + 1) / (d + 1)) + 1.0 for k, d in self.df.items()}
        self.chunk_entities: dict[str, set[str]] = defaultdict(set)
        for k, cids in self.mentions.items():
            for cid in cids:
                self.chunk_entities[cid].add(k)
        self.edge_mode = edge_mode
        self.G = self._build_nx(edge_mode)

    def _canonical(self, name: str) -> str:
        key = normalize_entity(name)
        return self.acronyms.get(key, key)  # an extracted acronym ("ptu") becomes its long form

    def _patterns(self) -> dict[tuple[str, ...], str]:
        pats: dict[tuple[str, ...], str] = {}
        for key, e in self.entities.items():
            pats[tuple(key.split())] = key
            for a in e.aliases:
                pats.setdefault((a,), key)
        return pats

    def match(self, text: str, longest_only: bool = False) -> list[str]:
        """Entity keys whose token sequence (or acronym) occurs in ``text``.

        With ``longest_only`` overlapping matches are resolved left to right in favour of the longest.
        """
        toks = tokens(text)
        pats = self._patterns()
        by_first: dict[str, list[tuple[str, ...]]] = defaultdict(list)
        for p in pats:
            by_first[p[0]].append(p)
        for v in by_first.values():
            v.sort(key=len, reverse=True)
        found: list[str] = []
        i = 0
        while i < len(toks):
            hit = None
            for p in by_first.get(toks[i], []):
                if tuple(toks[i:i + len(p)]) == p:
                    hit = p
                    if pats[p] not in found:
                        found.append(pats[p])
                    if longest_only:
                        break
            i += len(hit) if (hit and longest_only) else 1
        return found

    def _link_mentions(self) -> dict[str, set[str]]:
        """Chunk -> entity links from the chunk's section path and text. The chapter title is left out: it is the
        same for every chunk of a chapter, and linking it made every chunk 'mention' the chapter-title entities."""
        out: dict[str, set[str]] = defaultdict(set)
        for c in self.chunks:
            for key in self.match(f"{c.section}\n{c.text}"):
                out[key].add(c.chunk_id)
        return out

    def _build_nx(self, mode: str) -> nx.Graph:
        """Undirected entity graph: 'llm' relation edges, or 'cooc' edges between entities mentioned in one chunk."""
        G = nx.Graph()
        for key, e in self.entities.items():
            G.add_node(key, name=e.name, type=e.type, df=self.df.get(key, 0))
        if mode == "llm":
            for ed in self.edges:
                if G.has_edge(ed.head, ed.tail):
                    G[ed.head][ed.tail]["weight"] += 1
                    G[ed.head][ed.tail]["relations"].append(ed.relation)
                else:
                    G.add_edge(ed.head, ed.tail, weight=1, relations=[ed.relation])
        elif mode == "cooc":
            for ents in self.chunk_entities.values():
                ents = sorted(ents)
                for i, a in enumerate(ents):
                    for b in ents[i + 1:]:
                        w = G[a][b]["weight"] + 1 if G.has_edge(a, b) else 1
                        G.add_edge(a, b, weight=w, relations=["CO_MENTION"])
        else:
            raise ValueError(f"unknown edge mode {mode}")
        return G

    # ------------------------------------------------------------------------------------------- retrieval

    def expand(self, seeds: dict[str, float], hops: int, decay: float, max_neighbors: int) -> dict[str, float]:
        """Weights of the seed entities and of their neighbours up to ``hops`` away (weight x decay per hop).

        Each node passes weight to at most ``max_neighbors`` neighbours, chosen by edge weight, then IDF.
        """
        weights = dict(seeds)
        frontier = dict(seeds)
        for _ in range(hops):
            nxt: dict[str, float] = {}
            for node, w in frontier.items():
                if node not in self.G:
                    continue
                nbrs = sorted(self.G[node].items(), key=lambda kv: (-kv[1]["weight"], -self.idf.get(kv[0], 0.0), kv[0]))
                for nb, _attr in nbrs[:max_neighbors]:
                    nw = w * decay
                    if nw > weights.get(nb, 0.0) and nw > nxt.get(nb, 0.0):
                        nxt[nb] = nw
            for nb, nw in nxt.items():
                weights[nb] = max(weights.get(nb, 0.0), nw)
            frontier = nxt
        return weights

    def link_question(self, question: str, q_emb: np.ndarray | None = None, ent_keys: list[str] | None = None,
                      ent_emb: np.ndarray | None = None, fallback_k: int = 2) -> tuple[list[str], str]:
        """Seed entities of a question: longest exact matches; if none, the ``fallback_k`` nearest entity names."""
        seeds = [k for k in self.match(question, longest_only=True) if k in self.df]
        if seeds:
            return seeds, "string"
        if q_emb is None or ent_emb is None or ent_keys is None or len(ent_keys) == 0:
            return [], "none"
        sims = ent_emb @ q_emb.reshape(-1)
        order = np.argsort(-sims)[:fallback_k]
        return [ent_keys[i] for i in order], "dense"

    def chunk_scores(self, weights: dict[str, float], exclude: set[str] | frozenset[str] = frozenset()) -> dict[str, float]:
        """Chunk id -> sum over the weighted entities the chunk mentions of weight x IDF (chunks in ``exclude`` skipped).

        The sum is correctly rounded (``math.fsum``), so a score does not depend on the order in which the entities are
        visited: chunks whose contributions are equal get bit-identical scores and the documented tie-break decides
        between them, not floating-point rounding. (A plain running sum depends on that order, and graph expansion
        starts from a set of entities whose iteration order changes with Python's string-hash seed.)
        """
        parts: dict[str, list[float]] = defaultdict(list)
        for ent, w in weights.items():
            for cid in self.mentions.get(ent, ()):
                if cid not in exclude:
                    parts[cid].append(w * self.idf[ent])
        return {cid: math.fsum(p) for cid, p in parts.items()}

    def retrieve(self, seeds: list[str], dense_scores: np.ndarray, k: int, hops: int = 1, decay: float = 0.5,
                 max_neighbors: int = 10) -> list[tuple[int, float]]:
        """Chunks scored by sum over mentioned entities of weight x IDF; ties broken by dense similarity."""
        scores = self.chunk_scores(self.expand({s: 1.0 for s in seeds}, hops, decay, max_neighbors))
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], -float(dense_scores[self.row[kv[0]]]), kv[0]))
        return [(self.row[cid], s) for cid, s in ranked[:k]]

    def expand_from_chunks(self, vector_ranked: list[tuple[int, float]], n_seed_chunks: int = 3, decay: float = 0.5,
                           max_neighbors: int = 10) -> list[tuple[int, float]]:
        """Graph expansion of a vector result: keep its top ``n_seed_chunks``, then rank the other chunks by the
        IDF-weighted neighbours (one relation hop) of the entities those seed chunks mention (ties broken by chunk id),
        fused by RRF with the rest of the vector list. This is how a bridge chunk that shares no words with the question
        can be reached.
        """
        top = vector_ranked[:n_seed_chunks]
        top_ids = {self.chunks[r].chunk_id for r, _ in top}
        ents = {e for cid in top_ids for e in self.chunk_entities.get(cid, ()) if e in self.G and self.G.degree(e) > 0}
        weights = self.expand({e: 1.0 for e in ents}, 1, decay, max_neighbors)
        scores = self.chunk_scores({e: w for e, w in weights.items() if e not in ents}, exclude=top_ids)
        expansion = [(self.row[c], s) for c, s in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
        rest = [x for x in vector_ranked if self.chunks[x[0]].chunk_id not in top_ids]
        fused = [x for x in rrf([rest, expansion]) if self.chunks[x[0]].chunk_id not in top_ids]
        return list(top) + fused

    # ------------------------------------------------------------------------------------------- reporting

    def stats(self) -> dict:
        degs = [d for _, d in self.G.degree()]
        comps = list(nx.connected_components(self.G)) if len(self.G) else []
        covered = {cid for v in self.mentions.values() for cid in v}
        return {
            "edge_mode": self.edge_mode,
            "entities": len(self.entities),
            "entities_mentioned_in_corpus": len(self.mentions),
            "relation_edges_llm": len(self.edges),
            "nx_edges": self.G.number_of_edges(),
            "mean_degree": float(np.mean(degs)) if degs else 0.0,
            "largest_component": max((len(c) for c in comps), default=0),
            "components": len(comps),
            "chunks_with_entity": len(covered),
            "chunks_total": len(self.chunks),
            "acronym_aliases": sum(len(e.aliases) for e in self.entities.values()),
        }
