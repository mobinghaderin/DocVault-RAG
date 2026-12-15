"""Rank fusion.

BM25 scores are unbounded and corpus-dependent; cosine similarities sit in a narrow band
near the top of [-1, 1]. Adding them directly lets whichever scale is larger win.
Reciprocal Rank Fusion ignores scores and combines ranks: score(d) = sum 1 / (k + rank),
which is robust, needs no tuning per corpus, and works for any number of lists (several
retrievers, several rewritten queries).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Sequence


def reciprocal_rank_fusion[T: Hashable](
    rankings: Sequence[Sequence[T]], *, k: int = 60, weights: Sequence[float] | None = None
) -> list[tuple[T, float]]:
    """Fuse ranked lists (best first). Ties keep first-seen order, so output is stable."""
    weights = weights or [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    scores: dict[T, float] = defaultdict(float)
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, item in enumerate(ranking, start=1):
            scores[item] += weight / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])
