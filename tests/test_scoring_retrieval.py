"""Retrieval metrics over evidence pieces, answer key-term rule, statistics and rank fusion."""

import math

from amtgraph.retrieval import rrf
from amtgraph.scoring import bootstrap_diff, holm, key_terms_match, mcnemar_exact, piece_ranks, retrieval_metrics


def test_piece_ranks_and_metrics_multi_hop():
    ranked = ["a", "x", "b2", "y", "z", "c"]
    gold = [{"a"}, {"b1", "b2"}]  # piece 2 is satisfied by either chunk
    ranks = piece_ranks(ranked, gold)
    assert ranks == [1, 3]
    m = retrieval_metrics(ranks)
    assert m["recall@1"] == 0.5 and m["complete@1"] == 0.0
    assert m["recall@3"] == 1.0 and m["complete@3"] == 1.0
    assert m["mrr@10"] == 1.0
    assert retrieval_metrics(piece_ranks(["q"], gold))["recall@20"] == 0.0


def test_key_terms_all_groups_needed():
    terms = [["neoprene"], ["buna"]]
    assert key_terms_match("Seals are made of Neoprene or Buna-N.", terms)
    assert not key_terms_match("Seals are made of neoprene.", terms)


def test_rrf_rewards_agreement():
    fused = rrf([[(1, 0.9), (2, 0.8)], [(2, 5.0), (3, 4.0)]])
    assert fused[0][0] == 2
    assert math.isclose(fused[0][1], 1 / 62 + 1 / 61)


def test_statistics():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(0, 6) < 0.05
    d, lo, hi, p = bootstrap_diff([0, 0, 0, 0], [1, 1, 1, 1])
    assert d == 1.0 and lo == 1.0 and p == 0.0
