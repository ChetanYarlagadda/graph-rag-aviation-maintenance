"""Triple validation: schema, generic entities, domain/range rules, grounding and provenance."""

import json

from amtgraph.extract import extraction_windows, parse_extraction
from amtgraph.schema import Triple, check_triple, normalize_entity, singular


def test_normalize_entity():
    assert normalize_entity("The Brake Accumulators") == "brake accumulator"
    assert normalize_entity("assemblies") == "assembly"
    assert normalize_entity("gas") == "gas" and singular("glass") == "glass"
    assert normalize_entity("power transfer unit (PTU)") == "power transfer unit"


def test_check_triple_reasons():
    text = "The accumulator is charged with nitrogen. Bleeding the brakes removes air."
    ok = Triple(head="accumulator", head_type="component", relation="USES_MATERIAL", tail="nitrogen", tail_type="material")
    assert check_triple(ok, text) is None
    generic = ok.model_copy(update={"tail": "fluid"})
    assert check_triple(generic, text) == "generic_entity"
    loop = ok.model_copy(update={"tail": "accumulators"})
    assert check_triple(loop, text) == "self_loop"
    wrong_range = ok.model_copy(update={"tail_type": "component"})
    assert check_triple(wrong_range, text) == "type_mismatch"
    ungrounded = ok.model_copy(update={"tail": "helium"})
    assert check_triple(ungrounded, text) == "not_grounded"


def test_parse_extraction_keeps_valid_and_rejects_with_reasons(toy_chunks):
    window = toy_chunks[:2]
    reply = json.dumps({"triples": [
        ["accumulator", "component", "USES_MATERIAL", "nitrogen", "material"],   # kept, provenance chunk 1
        ["shear section", "component", "PART_OF", "pump", "component"],          # kept, provenance chunk 2
        ["accumulator", "gizmo", "PART_OF", "pump", "component"],                # invalid entity type
        ["accumulator", "component", "PART_OF", "hydraulic mule", "component"],  # not in the passage
        ["a", "b"],                                                              # wrong arity
    ]})
    ex = parse_extraction(reply, window)
    kept = {(t.head, t.tail): prov for t, prov in ex.kept}
    assert kept == {("accumulator", "nitrogen"): ["1-001"], ("shear section", "pump"): ["1-002"]}
    assert sorted(r for _, r in ex.rejected) == ["not_grounded", "schema", "schema"]
    assert parse_extraction("not json", window).parse_ok is False


def test_extraction_windows_are_a_systematic_sample(toy_chunks):
    wins = extraction_windows(toy_chunks, size=2, every=2)
    assert [[c.chunk_id for c in w] for w in wins] == [["1-001", "1-002"], ["1-005"]]
