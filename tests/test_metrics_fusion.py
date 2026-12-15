import math

import pytest

from docvault_rag.evals.metrics import (
    dedupe,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
)
from docvault_rag.retrieval.fusion import reciprocal_rank_fusion


def test_metrics_on_a_known_ranking():
    ranked = ["d3", "d1", "d9", "d2"]
    rel = {"d1": 1, "d2": 1, "d7": 1}
    assert recall_at_k(ranked, rel, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, rel, 4) == pytest.approx(2 / 3)
    assert hit_at_k(ranked, rel, 1) == 0.0
    assert hit_at_k(ranked, rel, 2) == 1.0
    assert mrr_at_k(ranked, rel, 10) == 0.5
    assert mrr_at_k(ranked, rel, 1) == 0.0
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(ranked, rel, 10) == pytest.approx(dcg / idcg)


def test_ndcg_uses_graded_relevance():
    rel = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b"], rel, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["b", "a"], rel, 10) < 1.0


def test_dedupe_keeps_best_rank_per_document():
    assert dedupe(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]


def test_percentile_nearest_rank():
    assert percentile([5, 1, 3, 2, 4], 50) == 3
    assert percentile([5, 1, 3, 2, 4], 95) == 5
    assert percentile([], 50) == 0.0


def test_rrf_rewards_agreement_between_retrievers():
    bm25 = ["a", "b", "c"]
    vector = ["c", "d", "a"]
    fused = [item for item, _ in reciprocal_rank_fusion([bm25, vector], k=60)]
    assert fused[:2] == ["a", "c"]  # in both lists
    assert set(fused) == {"a", "b", "c", "d"}


def test_rrf_weights_and_validation():
    fused = reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0, 2.0])
    assert fused[0][0] == "b"
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], weights=[1.0, 2.0])
