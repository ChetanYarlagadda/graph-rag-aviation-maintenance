"""Chunking, gold-evidence location, the LLM reply cache and the Cypher export."""

from amtgraph.chunking import Section, chunk_sections, merge_small, split_sentences
from amtgraph.evalset import Question, locate_evidence
from amtgraph.graph import KnowledgeGraph
from amtgraph.llm import CachedChat, ChatReply
from amtgraph.neo4j_export import RETRIEVAL_CYPHER, cypher_string, export_cypher
from amtgraph.pdfparse import clean_text, join_lines
from amtgraph.schema import Triple


def test_sentence_split_respects_abbreviations():
    s = split_sentences("Wash parts in solvent, i.e. Stoddard solvent. Dry them. See Fig. 3 for details.")
    assert s == ["Wash parts in solvent, i.e. Stoddard solvent.", "Dry them.", "See Fig. 3 for details."]


def test_line_joining_and_cleaning():
    assert join_lines(["non-", "pressurized reservoir", "contami­", "nation"]) == "non-pressurized reservoir contamination"
    assert clean_text("• Spoilers’ position – up") == "- Spoilers' position - up"


def test_small_sections_merge_and_chunks_are_balanced():
    long = " ".join(f"Sentence number {i} is here." for i in range(80))  # 400 words
    secs = merge_small([Section(1, ["Pumps"], ["Short intro."]), Section(1, ["Pumps", "Piston Pump"], [long])])
    assert len(secs) == 1 and secs[0].body[0] == "Short intro."
    chunks = chunk_sections(secs, {1: "Chapter One"}, target=180)
    assert len(chunks) == 2
    assert abs(chunks[0].n_words - chunks[1].n_words) < 30
    assert chunks[0].header == "Chapter One > Pumps > Piston Pump"
    assert chunks[0].indexed_text().startswith("Chapter One > Pumps > Piston Pump\n")


def test_locate_evidence_and_flags(toy_chunks):
    good = Question("M1", "multi", "bridge", "q", "a", [["x"]], [["brake accumulator is an emergency source"], ["dry  nitrogen"]])
    collapsible = Question("M2", "multi", "bridge", "q", "a", [["x"]], [["EDP is mounted"], ["shear section"]])
    missing = Question("S1", "single", "lookup", "q", "a", [["x"]], [["not in the corpus at all"]])
    problems = locate_evidence([good, collapsible, missing], toy_chunks)
    assert good.gold == [{"1-003"}, {"1-004"}]
    assert any("M2" in p and "one chunk satisfies both" in p for p in problems)
    assert any("S1" in p and "quote not found" in p for p in problems)


class FakeModel:
    name = "fake:model"
    options = {"temperature": 0.0}

    def __init__(self):
        self.calls = 0

    def chat(self, messages, schema, max_tokens):
        self.calls += 1
        return ChatReply('{"answer": "ok", "citations": [1]}', 1.5)


def test_cached_chat_hits_on_identical_request(tmp_path):
    inner = FakeModel()
    llm = CachedChat(inner, tmp_path / "cache.sqlite")
    msgs = [{"role": "user", "content": "hello"}]
    a = llm.chat(msgs, {"type": "object"}, 50)
    b = llm.chat(msgs, {"type": "object"}, 50)
    c = llm.chat(msgs, {"type": "object"}, 60)  # different max_tokens -> new call
    assert inner.calls == 2 and not a.cached and b.cached and not c.cached
    assert b.latency_s == 1.5 and llm.total_model_seconds() == (2, 3.0)


def test_cypher_export_escapes_strings(tmp_path, toy_chunks):
    assert cypher_string("O'Brien \\ 'x'") == "'O\\'Brien \\\\ \\'x\\''"
    t = Triple(head="accumulator", head_type="component", relation="USES_MATERIAL", tail="nitrogen", tail_type="material")
    kg = KnowledgeGraph([(t, ["1-001"])], toy_chunks, {})
    n = export_cypher(kg, toy_chunks, tmp_path / "g.cypher")
    text = (tmp_path / "g.cypher").read_text(encoding="utf-8")
    assert n >= 5 and "MERGE (h)-[r:RELATED {relation: row.relation}]->(t)" in text
    assert text.count("UNWIND") == n - 2
    assert "$seeds" in RETRIEVAL_CYPHER and "$k" in RETRIEVAL_CYPHER
