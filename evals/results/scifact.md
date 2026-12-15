### BEIR/scifact (test) (300 queries, 5183 documents)

Embeddings `fastembed:BAAI/bge-small-en-v1.5`, reranker `cross-encoder:Xenova/ms-marco-MiniLM-L-6-v2`, LLM route `n/a`.

| Chunking | Retrieval | recall@5 | recall@10 | recall@20 | mrr@10 | ndcg@10 | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| structure | bm25 | 0.758 | 0.822 | 0.856 | 0.646 | 0.684 | 192 | 756 |
| structure | vector | 0.772 | 0.852 | 0.884 | 0.691 | 0.726 | 11 | 15 |
| structure | hybrid (RRF) | 0.803 | 0.849 | 0.910 | 0.702 | 0.736 | 479 | 1373 |
| structure | hybrid + rerank | 0.774 | 0.841 | 0.885 | 0.679 | 0.712 | 1854 | 2940 |
| recursive | bm25 | 0.757 | 0.815 | 0.855 | 0.646 | 0.682 | 474 | 1324 |
| recursive | vector | 0.774 | 0.852 | 0.881 | 0.689 | 0.724 | 12 | 16 |
| recursive | hybrid (RRF) | 0.804 | 0.862 | 0.910 | 0.708 | 0.742 | 482 | 1357 |
| recursive | hybrid + rerank | 0.784 | 0.839 | 0.888 | 0.683 | 0.715 | 1891 | 2949 |
| fixed | bm25 | 0.753 | 0.819 | 0.860 | 0.650 | 0.686 | 96 | 490 |
| fixed | vector | 0.778 | 0.844 | 0.876 | 0.696 | 0.728 | 13 | 18 |
| fixed | hybrid (RRF) | 0.801 | 0.865 | 0.915 | 0.704 | 0.738 | 102 | 157 |
| fixed | hybrid + rerank | 0.780 | 0.836 | 0.888 | 0.685 | 0.715 | 1606 | 1860 |
| semantic | bm25 | 0.751 | 0.814 | 0.855 | 0.647 | 0.682 | 94 | 688 |
| semantic | vector | 0.777 | 0.830 | 0.876 | 0.679 | 0.712 | 16 | 22 |
| semantic | hybrid (RRF) | 0.801 | 0.865 | 0.914 | 0.688 | 0.726 | 101 | 156 |
| semantic | hybrid + rerank | 0.785 | 0.847 | 0.886 | 0.682 | 0.715 | 1391 | 1665 |
