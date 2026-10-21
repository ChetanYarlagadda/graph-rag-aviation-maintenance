"""Tables and a Cypher script for loading the knowledge graph into Neo4j (the verified run used NetworkX)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from amtgraph.chunking import Chunk
from amtgraph.graph import KnowledgeGraph

# k-hop graph retrieval in Cypher, equivalent in spirit to KnowledgeGraph.retrieve (no neighbour cap, no dense tie-break)
RETRIEVAL_CYPHER = """
MATCH (s:Entity) WHERE s.key IN $seeds
MATCH (s)-[:RELATED*0..1]-(e:Entity)
WITH DISTINCT e, CASE WHEN e.key IN $seeds THEN 1.0 ELSE $decay END AS w
MATCH (c:Chunk)-[:MENTIONS]->(e)
RETURN c.chunk_id AS chunk_id, sum(w * e.idf) AS score
ORDER BY score DESC LIMIT $k
""".strip()


def graph_tables(kg: KnowledgeGraph) -> dict[str, pd.DataFrame]:
    """Entities, relation edges and chunk mentions as flat tables (one row per node or relationship)."""
    ents = pd.DataFrame([{"key": k, "name": e.name, "type": e.type, "aliases": ";".join(sorted(e.aliases)),
                          "n_triples": sum(e.names.values()), "df": kg.df.get(k, 0), "idf": round(kg.idf.get(k, 0.0), 4)}
                         for k, e in kg.entities.items()]).sort_values("key")
    rels = pd.DataFrame([{"head": ed.head, "relation": ed.relation, "tail": ed.tail, "chunks": ";".join(ed.chunks)}
                         for ed in kg.edges])
    ments = pd.DataFrame([{"chunk_id": cid, "key": k} for k, cids in kg.mentions.items() for cid in sorted(cids)])
    return {"entities": ents, "relations": rels, "mentions": ments.sort_values(["chunk_id", "key"])}


def cypher_string(s: str) -> str:
    """A Cypher single-quoted string literal with backslashes and quotes escaped."""
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n") + "'"


def _unwind(rows: list[dict], body: str, batch: int = 200) -> list[str]:
    out = []
    for i in range(0, len(rows), batch):
        items = ", ".join("{" + ", ".join(f"{k}: {cypher_string(str(v)) if isinstance(v, str) else json.dumps(v)}"
                                          for k, v in r.items()) + "}" for r in rows[i:i + batch])
        out.append(f"UNWIND [{items}] AS row\n{body};")
    return out


def export_cypher(kg: KnowledgeGraph, chunks: list[Chunk], path: Path) -> int:
    """Write a standalone Cypher script (constraints + batched MERGE statements); returns the number of statements."""
    t = graph_tables(kg)
    stmts = ["CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (e:Entity) REQUIRE e.key IS UNIQUE;",
             "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE;"]
    stmts += _unwind([{"chunk_id": c.chunk_id, "chapter": c.chapter, "section": c.section, "pages": c.pages, "text": c.text}
                      for c in chunks],
                     "MERGE (c:Chunk {chunk_id: row.chunk_id}) SET c.chapter = row.chapter, c.section = row.section, "
                     "c.pages = row.pages, c.text = row.text")
    stmts += _unwind(t["entities"].to_dict("records"),
                     "MERGE (e:Entity {key: row.key}) SET e.name = row.name, e.type = row.type, e.aliases = row.aliases, "
                     "e.df = row.df, e.idf = row.idf")
    if len(t["relations"]):
        stmts += _unwind(t["relations"].to_dict("records"),
                         "MATCH (h:Entity {key: row.head}), (t:Entity {key: row.tail}) "
                         "MERGE (h)-[r:RELATED {relation: row.relation}]->(t) SET r.chunks = row.chunks")
    stmts += _unwind(t["mentions"].to_dict("records"),
                     "MATCH (c:Chunk {chunk_id: row.chunk_id}), (e:Entity {key: row.key}) MERGE (c)-[:MENTIONS]->(e)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(stmts) + "\n", encoding="utf-8")
    return len(stmts)
