# Retrieval evaluation

25 gold questions (evaluation/gold_set.yaml). Relevance = the chunk text contains the
verified answer string. recall@k = share of required evidence (one per fiscal year for
multi-year questions) found in the top k; all@k = every required piece found; MRR over top 10.

## Overall

| Config | Description | hit@1 | hit@3 | hit@5 | recall@5 | all@5 | recall@10 | MRR | s/query |
|---|---|---|---|---|---|---|---|---|---|
| baseline_dense | Original: legacy chunks, dense only | 0.080 | 0.160 | 0.320 | 0.307 | 0.280 | 0.540 | 0.180 | 0.12 |
| dense | New chunks, dense only | 0.440 | 0.560 | 0.760 | 0.693 | 0.640 | 0.853 | 0.560 | 0.08 |
| bm25 | New chunks, BM25 only | 0.280 | 0.520 | 0.640 | 0.613 | 0.560 | 0.827 | 0.440 | 0.00 |
| hybrid_rrf | Dense + BM25, RRF | 0.400 | 0.800 | 0.920 | 0.853 | 0.760 | 0.907 | 0.608 | 0.09 |
| hybrid_rrf_year | Dense + BM25, RRF, year-aware (app default) | 0.480 | 0.840 | 0.960 | 0.893 | 0.800 | 0.967 | 0.658 | 0.08 |
| rerank_replace | + MiniLM cross-encoder, reranker order only | 0.520 | 0.760 | 0.880 | 0.787 | 0.720 | 0.947 | 0.658 | 5.84 |
| rerank_fuse | + MiniLM cross-encoder, fused with hybrid order | 0.520 | 0.840 | 0.920 | 0.880 | 0.840 | 0.987 | 0.673 | 6.00 |

## recall@5 by category

| Config | failure_case (n=1) | implicit_year (n=1) | multi_year (n=6) | paraphrase (n=3) | single (n=14) |
|---|---|---|---|---|---|
| baseline_dense | 0.000 | 0.000 | 0.278 | 0.333 | 0.357 |
| dense | 0.000 | 1.000 | 0.556 | 0.333 | 0.857 |
| bm25 | 1.000 | 0.000 | 0.556 | 0.333 | 0.714 |
| hybrid_rrf | 1.000 | 1.000 | 0.722 | 0.667 | 0.929 |
| hybrid_rrf_year | 1.000 | 1.000 | 0.722 | 1.000 | 0.929 |
| rerank_replace | 1.000 | 1.000 | 0.444 | 0.667 | 0.929 |
| rerank_fuse | 1.000 | 1.000 | 0.500 | 1.000 | 1.000 |

## First relevant rank per question (— = not in top 10; multi-year lists one rank per year)

| Question | baseline_dense | dense | bm25 | hybrid_rrf | hybrid_rrf_year | rerank_replace | rerank_fuse |
|---|---|---|---|---|---|---|---|
| `rd_fy2024` (failure_case) | — | — | 3 | 5 | 4 | 4 | 3 |
| `rd_fy2022` (single) | — | 4 | 1 | 3 | 1 | 1 | 1 |
| `revenue_fy2024` (single) | — | 1 | 1 | 1 | 1 | 2 | 2 |
| `revenue_fy2022` (single) | 6 | 1 | 2 | 1 | 1 | 2 | 1 |
| `net_income_fy2023` (single) | — | 5 | — | 1 | 1 | 1 | 1 |
| `operating_income_fy2024` (single) | — | 4 | 4 | 1 | 1 | 1 | 1 |
| `employees_fy2024` (single) | 6 | 3 | 2 | 3 | 1 | 1 | 1 |
| `ms_cloud_fy2024` (single) | 3 | 1 | 7 | 2 | 2 | 1 | 1 |
| `activision` (single) | 1 | 1 | 3 | 1 | 1 | 1 | 1 |
| `nuance` (single) | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| `azure_fy2023` (single) | 6 | 6 | 6 | 3 | 3 | 6 | 5 |
| `dividend_fy2023` (single) | — | 6 | 1 | 2 | 3 | 5 | 3 |
| `linkedin_fy2022` (single) | — | 2 | — | — | 7 | 1 | 5 |
| `intelligent_cloud_fy2022` (single) | 4 | 4 | 5 | 4 | 2 | 3 | 2 |
| `m365_consumer_fy2024` (single) | 4 | 1 | 5 | 1 | 1 | 1 | 1 |
| `headcount_paraphrase` (paraphrase) | 4 | 1 | 1 | 1 | 1 | 1 | 1 |
| `rd_paraphrase` (paraphrase) | — | — | 10 | 6 | 5 | 3 | 2 |
| `profit_paraphrase` (paraphrase) | — | 6 | 7 | 1 | 1 | 7 | 3 |
| `latest_net_income` (implicit_year) | 10 | 1 | — | 2 | 2 | 1 | 1 |
| `revenue_trend` (multi_year) | —,— | 1,1 | 1,3 | 2,2 | 3,3 | —,— | 9,9 |
| `rd_three_years` (multi_year) | —,—,— | 7,7,— | 3,3,— | 2,2,— | 2,2,— | 1,8,9 | 1,2,9 |
| `headcount_trend` (multi_year) | 8,10 | 1,— | 1,4 | 1,3 | 1,4 | 1,10 | 1,4 |
| `azure_trend` (multi_year) | 4,3,9 | —,10,1 | 2,7,4 | 5,6,2 | 4,8,3 | 10,—,3 | 7,—,3 |
| `ms_cloud_trend` (multi_year) | 4,5 | 4,5 | 6,— | 3,— | 3,10 | 5,2 | 3,4 |
| `linkedin_trend` (multi_year) | —,9 | 3,— | 8,— | 4,— | 5,— | 5,10 | 7,10 |
