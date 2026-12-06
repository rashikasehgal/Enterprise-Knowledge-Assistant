# Live end-to-end smoke test

Run: 2026-11-26 01:40 · model `openai/gpt-oss-120b` · reranker off · LLM verification on

**8/9 checks passed.** LLM output varies between runs.

| Case | Pass | Route | Confidence | LLM calls | Seconds | Notes |
|---|---|---|---|---|---|---|
| SQL aggregate | ✅ | sql | high | 3 | 1.5 | ok |
| SQL follow-up | ✅ | sql | high | 3 | 0.9 | ok |
| SQL with year | ✅ | sql | high | 3 | 0.9 | ok |
| RAG failure case (FY2024 R&D) | ✅ | rag | high | 3 | 14.4 | ok |
| RAG multi-year | ✅ | rag | high | 3 | 36.5 | ok |
| RAG implicit year | ✅ | rag | high | 3 | 46.0 | ok |
| Hybrid comparison | ✅ | hybrid | high | 6 | 55.7 | ok |
| Out of scope | ✅ | out_of_scope | high | 1 | 10.8 | ok |
| Insufficient evidence | ❌ | out_of_scope | high | 1 | 12.8 | route out_of_scope != rag; expected an insufficient-evidence answer |

## Answers

### SQL aggregate
**Q:** What are our total sales by region?

**A (high):** Central: 501,239.89  
South: 391,721.91  
West: 725,457.82  
East: 678,781.24

SQL: `SELECT region, SUM(sales) AS total_sales FROM superstore_sales GROUP BY region`
Why: SQL query executed successfully against the sales database. | 4 row(s) returned. | Every figure in the answer matches the SQL result.

### SQL follow-up
**Q:** What about profit for those regions?

**A (high):** West: 108,418.45  
East: 91,522.78  
South: 46,749.43  
Central: 39,706.36

SQL: `SELECT region, SUM(profit) AS total_profit FROM superstore_sales GROUP BY region`
Why: SQL query executed successfully against the sales database. | 4 row(s) returned. | Every figure in the answer matches the SQL result.

### SQL with year
**Q:** What were our total sales in 2017?

**A (high):** Our total sales in 2017 were 733,215.26.

SQL: `SELECT SUM(sales) AS total_sales FROM superstore_sales WHERE YEAR(order_date) = 2017`
Why: SQL query executed successfully against the sales database. | 1 row(s) returned. | Every figure in the answer matches the SQL result.

### RAG failure case (FY2024 R&D)
**Q:** How much did Microsoft spend on research and development in fiscal year 2024?

**A (high):** Microsoft’s research and development expense was $29,510 million in fiscal year 2024[4].

Sources: [1] FY2024 p.53; [2] FY2024 p.34; [3] FY2024 p.22; [4]* FY2024 p.33-34; [5] FY2024 p.21; [6] FY2024 p.15
Why: 100% of factual sentences carry a citation. | No reranker score available; retrieval similarity alone is not treated as proof. | All 1 figure(s) trace to the cited excerpts. | Claim verification: 100% of 1 claim(s) supported.

### RAG multi-year
**Q:** How did Microsoft's total revenue change from fiscal year 2022 to fiscal year 2024?

**A (high):** - FY 2022 total revenue: $198,270 million [3]  
- FY 2024 total revenue: $245,122 million [3]  

The change from FY 2022 to FY 2024 is an increase of $46,852 million.

Sources: [1] FY2022 p.46-47; [2] FY2023 p.31-32; [3]* FY2024 p.81; [4] FY2022 p.36; [5] FY2023 p.29; [6] FY2024 p.28-29
Why: 100% of factual sentences carry a citation. | No reranker score available; retrieval similarity alone is not treated as proof. | All 3 figure(s) trace to the cited excerpts. | Claim verification: 100% of 3 claim(s) supported.

### RAG implicit year
**Q:** How many full-time employees did Microsoft have in the most recent fiscal year?

**A (high):** Microsoft had approximately 228,000 full-time employees in fiscal year 2024 [2]

Sources: [1] FY2024 p.27; [2]* FY2024 p.15; [3] FY2024 p.2; [4] FY2024 p.15-16; [5] FY2024 p.28; [6] FY2024 p.77-78
Why: 100% of factual sentences carry a citation. | No reranker score available; retrieval similarity alone is not treated as proof. | All 1 figure(s) trace to the cited excerpts. | Claim verification: 100% of 1 claim(s) supported.

### Hybrid comparison
**Q:** How does our total sales compare to Microsoft's total revenue in fiscal year 2024?

**A (high):** Our total sales of 2,297,200.86 (in dollars) are tiny compared with Microsoft’s FY 2024 revenue of $245,122 million (i.e., $245,122,000,000) [4]; Microsoft’s revenue is about $245,122,000,000 ÷ 2,297,200.86 ≈ 106,735 times larger. This comparison spans different periods (our data cover 2014-2017, Microsoft’s figures are FY 2022-2024), so it illustrates scale rather than a like-for-like performance benchmark.

Sources: [1] FY2024 p.80-81; [2] FY2024 p.81; [3] FY2024 p.73; [4]* FY2024 p.44-45; [5] FY2024 p.37-38; [6] FY2024 p.46
SQL: `SELECT SUM(sales) AS total_sales FROM superstore_sales`
Why: SQL side: SQL result retrieved and the answer's figures match it. | Document side: Answer is backed by cited, verified evidence from the reports. | All figures in the combined answer trace to the SQL result or the reports.

### Out of scope
**Q:** What is Apple's revenue this year?

**A (high):** I can only answer questions about our internal sales data (Superstore orders, 2014–2017) and Microsoft's annual reports for fiscal years 2022–2024. This question is outside those sources, so I won't guess an answer.

Why: Planner classified the question as out of scope.

### Insufficient evidence
**Q:** What revenue does Microsoft forecast for fiscal year 2030?

**A (high):** I can only answer questions about our internal sales data (Superstore orders, 2014–2017) and Microsoft's annual reports for fiscal years 2022–2024. This question is outside those sources, so I won't guess an answer.

Why: Planner classified the question as out of scope.

