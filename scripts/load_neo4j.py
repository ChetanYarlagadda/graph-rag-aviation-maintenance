"""Load the extracted knowledge graph into Neo4j.

    python scripts/load_neo4j.py --dry-run                                   # check the tables, no database needed
    python scripts/load_neo4j.py --uri bolt://localhost:7687 --user neo4j --password <password>   # needs `pip install neo4j`

scripts/run_pipeline.py also writes the same graph as a standalone Cypher script (data/neo4j/graph.cypher) that
can be piped into cypher-shell.

Input: the tables written by scripts/run_pipeline.py (reports/results/chunks.csv, graph_entities.csv,
graph_relations.csv, graph_mentions.csv). The graph model is

    (:Chunk {chunk_id, chapter, section, pages, text})-[:MENTIONS]->(:Entity {key, name, type, aliases, df, idf})
    (:Entity)-[:RELATED {relation, chunks}]->(:Entity)

and amtgraph.neo4j_export.RETRIEVAL_CYPHER is the k-hop retrieval query. The verified run of this project used the
in-process NetworkX graph; this loader is provided for real use and was not run against a live database.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from amtgraph.neo4j_export import RETRIEVAL_CYPHER  # noqa: E402

RES = ROOT / "reports" / "results"
STATEMENTS = {
    "chunks": "UNWIND $rows AS row MERGE (c:Chunk {chunk_id: row.chunk_id}) "
              "SET c.chapter = row.chapter, c.section = row.section, c.pages = row.pages, c.text = row.text",
    "entities": "UNWIND $rows AS row MERGE (e:Entity {key: row.key}) "
                "SET e.name = row.name, e.type = row.type, e.aliases = row.aliases, e.df = row.df, e.idf = row.idf",
    "relations": "UNWIND $rows AS row MATCH (h:Entity {key: row.head}), (t:Entity {key: row.tail}) "
                 "MERGE (h)-[r:RELATED {relation: row.relation}]->(t) SET r.chunks = row.chunks",
    "mentions": "UNWIND $rows AS row MATCH (c:Chunk {chunk_id: row.chunk_id}), (e:Entity {key: row.key}) "
                "MERGE (c)-[:MENTIONS]->(e)",
}
CONSTRAINTS = ["CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (e:Entity) REQUIRE e.key IS UNIQUE",
               "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE"]


def load_tables(res: Path) -> dict[str, list[dict]]:
    """Rows for every node and relationship type, with missing values as empty strings."""
    files = {"chunks": "chunks.csv", "entities": "graph_entities.csv", "relations": "graph_relations.csv",
             "mentions": "graph_mentions.csv"}
    out = {}
    for name, f in files.items():
        df = pd.read_csv(res / f).fillna("")
        if name == "chunks":
            df = df[["chunk_id", "chapter", "section", "pages", "text"]]
        out[name] = df.to_dict("records")
    return out


def load_into_neo4j(tables: dict[str, list[dict]], uri: str, user: str, password: str, batch: int = 500) -> None:
    """Parameterised batched MERGE through the official driver, then one example retrieval query."""
    from neo4j import GraphDatabase  # optional dependency

    with GraphDatabase.driver(uri, auth=(user, password)) as driver, driver.session() as s:
        for c in CONSTRAINTS:
            s.run(c)
        for name in ("chunks", "entities", "relations", "mentions"):
            rows = tables[name]
            for i in range(0, len(rows), batch):
                s.run(STATEMENTS[name], rows=rows[i:i + batch])
            print(f"loaded {len(rows)} {name}")
        rec = s.run(RETRIEVAL_CYPHER, seeds=["accumulator"], decay=0.5, k=5).data()
        print("example retrieval for seed 'accumulator':", rec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="read and check the tables without connecting")
    ap.add_argument("--uri", default="bolt://localhost:7687")
    ap.add_argument("--user", default="neo4j")
    ap.add_argument("--password")
    args = ap.parse_args()
    tables = load_tables(RES)
    if args.dry_run:
        for name, rows in tables.items():
            print(f"{name}: {len(rows)} rows, columns {list(rows[0]) if rows else []}")
    else:
        if not args.password:
            raise SystemExit("--password is required to connect (or use --cypher-out)")
        load_into_neo4j(tables, args.uri, args.user, args.password)


if __name__ == "__main__":
    main()
