"""Knowledge graph: acronym aliases, mention linking, k-hop retrieval and graph expansion of a vector result."""

import numpy as np

from amtgraph.graph import KnowledgeGraph, find_acronyms
from amtgraph.schema import Triple


def T(h, ht, r, t, tt):
    return Triple(head=h, head_type=ht, relation=r, tail=t, tail_type=tt)


def test_find_acronyms_spaces_and_hyphens():
    acr = find_acronyms(["An engine-driven pump (EDP) and a power transfer unit (PTU) and a ram air turbine (RAT)."])
    assert acr == {"edp": "engine-driven pump", "ptu": "power transfer unit", "rat": "ram air turbine"}


def test_mentions_use_acronym_alias_and_plural(toy_chunks):
    triples = [(T("engine-driven pump", "component", "CONNECTED_TO", "accumulator", "component"), ["1-001"])]
    kg = KnowledgeGraph(triples, toy_chunks, find_acronyms([c.text for c in toy_chunks]))
    # "EDP" in chunk 2 is linked to the long form, and "accumulator" is found in chunks 1 and 3
    assert kg.mentions["engine-driven pump"] == {"1-001", "1-002"}
    assert kg.mentions["accumulator"] == {"1-001", "1-003"}
    assert kg.idf["engine-driven pump"] > 0


def test_one_hop_expansion_reaches_bridge_chunk(toy_chunks):
    # question mentions only "brake accumulator"; nitrogen is one relation hop away and appears in the tire chunk
    triples = [(T("brake accumulator", "component", "USES_MATERIAL", "nitrogen", "material"), ["1-003"]),
               (T("tire", "component", "USES_MATERIAL", "dry nitrogen", "material"), ["1-004"])]
    kg = KnowledgeGraph(triples, toy_chunks, {})
    seeds, how = kg.link_question("What does the brake accumulator store?")
    assert seeds == ["brake accumulator"] and how == "string"
    dense = np.zeros(len(toy_chunks))
    no_hop = [toy_chunks[r].chunk_id for r, _ in kg.retrieve(seeds, dense, 5, hops=0)]
    one_hop = [toy_chunks[r].chunk_id for r, _ in kg.retrieve(seeds, dense, 5, hops=1)]
    assert no_hop == ["1-003"]
    assert one_hop[0] == "1-003" and "1-001" in one_hop  # chunk 1 mentions nitrogen, reached through the edge


def test_longest_match_linking_prefers_specific_entity(toy_chunks):
    triples = [(T("brake accumulator", "component", "PART_OF", "brake", "system"), ["1-003"]),
               (T("accumulator", "component", "USES_MATERIAL", "nitrogen", "material"), ["1-001"])]
    kg = KnowledgeGraph(triples, toy_chunks, {})
    assert kg.link_question("Where is the brake accumulator?")[0] == ["brake accumulator"]


def test_expand_from_chunks_keeps_vector_head_and_adds_neighbours(toy_chunks):
    triples = [(T("accumulator", "component", "USES_MATERIAL", "nitrogen", "material"), ["1-001"]),
               (T("metering valve", "component", "PART_OF", "nose wheel steering", "system"), ["1-005"])]
    kg = KnowledgeGraph(triples, toy_chunks, {})
    vector = [(2, 0.9), (1, 0.5), (4, 0.4), (3, 0.1), (0, 0.05)]  # rows: 1-003 first
    out = [toy_chunks[r].chunk_id for r, _ in kg.expand_from_chunks(vector, n_seed_chunks=1)]
    assert out[0] == "1-003"
    assert sorted(out) == sorted(c.chunk_id for c in toy_chunks)  # a permutation, nothing lost
    # nitrogen (neighbour of 'accumulator', mentioned in 1-003) lifts the nitrogen chunks above the vector order
    assert out.index("1-004") < 4


def test_cooccurrence_graph_links_entities_in_same_chunk(toy_chunks):
    triples = [(T("accumulator", "component", "USES_MATERIAL", "nitrogen", "material"), ["1-001"]),
               (T("shear section", "component", "PART_OF", "pump", "component"), ["1-002"])]
    kg = KnowledgeGraph(triples, toy_chunks, {}, edge_mode="cooc")
    assert kg.G.has_edge("accumulator", "nitrogen")
    assert not kg.G.has_edge("accumulator", "shear section")
