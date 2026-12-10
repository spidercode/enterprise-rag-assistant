
# Retrieval Evaluation Report

## 1. Overview

This document presents the retrieval evaluation results for the Enterprise RAG Assistant.

The objective is to measure how effectively different retrieval strategies identify relevant document chunks for user queries. The evaluation compares semantic search, hybrid retrieval using Reciprocal Rank Fusion (RRF), and hybrid retrieval combined with cross-encoder reranking.

### Evaluation Dataset

- **Dataset:** `esg_technology_evaluation_30.json`
- **Total questions:** 30
- **Answerable questions:** 28
- **Unanswerable questions:** 2
- **Source document:** `451-esg-and-tech-dckb-report.pdf`

### Evaluation Objectives

1. Measure retrieval relevance using Recall@K and Precision@K.
2. Evaluate ranking quality using Mean Reciprocal Rank (MRR).
3. Compare semantic and hybrid retrieval strategies.
4. Measure candidate retrieval coverage before reranking.
5. Identify retrieval failures and areas for improvement.


## 2. Evaluation Methodology

### Retrieval Metrics

We use the following metrics to evaluate retrieval quality:

| Metric | Description |
|---|---|
| Recall@K | Measures the proportion of relevant chunks retrieved within the top K results. |
| Precision@K | Measures the proportion of retrieved chunks within the top K that are relevant. |
| MRR@K | Measures how highly the first relevant chunk is ranked. |

### Candidate Recall

Candidate recall measures how effectively the initial retrieval systems identify relevant chunks before ranking and reranking.

We evaluate three candidate-recall measurements:

- **Semantic Recall@20:** Relevant chunks found among the top 20 semantic-search results.
- **Full-text Recall@20:** Relevant chunks found among the top 20 full-text-search results.
- **Union Recall@40:** Relevant chunks found in the deduplicated union of both candidate lists.

### Retrieval Strategies Compared

The evaluation compares five retrieval strategies:

1. **Semantic Search:** Retrieves chunks using vector similarity.
2. **Hybrid 1:1:** Combines semantic and full-text retrieval using equally weighted Reciprocal Rank Fusion (RRF).
3. **Hybrid 2:1:** Gives semantic retrieval twice the weight of full-text retrieval.
4. **Hybrid 1:2:** Gives full-text retrieval twice the weight of semantic retrieval.
5. **Hybrid 1:1 + Cross-Encoder Reranking:** Applies equal-weight RRF followed by a cross-encoder to refine the ranking of retrieved candidates.

### Evaluation Configuration

- **Candidate limit:** 20 results per retrieval method.
- **RRF constant (k):** 60.
- **Final evaluation cutoff:** Top 3 and top 5.
- **Reranking:** Applied to the fused candidate list.


## 3. Comparative Retrieval Results

The following table compares the performance of all five retrieval strategies on the 30-question evaluation dataset.

| Metric | Semantic | Hybrid 1:1 | Hybrid 2:1 | Hybrid 1:2 | Hybrid 1:1 + Reranker |
|---|---:|---:|---:|---:|---:|
| Recall@3 | 46.41% | 54.77% | 54.98% | 53.73% | **63.19%** |
| Precision@3 | 30.95% | 33.33% | 33.33% | 33.33% | **38.10%** |
| Recall@5 | 63.95% | 66.20% | 65.52% | 67.27% | **71.68%** |
| Precision@5 | 26.43% | 25.71% | 25.71% | 25.71% | **27.86%** |
| MRR@5 | 55.48% | 57.44% | 57.86% | 54.58% | **75.12%** |

### Key Observations

1. **Hybrid retrieval improves recall:** All three hybrid configurations outperform semantic search in Recall@3 and Recall@5.
2. **Weight adjustments have limited impact:** The 2:1 and 1:2 configurations produce relatively similar results to equal-weight RRF.
3. **Cross-encoder reranking improves ranking quality:** Hybrid 1:1 with reranking achieves the highest MRR@5 at 75.12%.
4. **Improved top-K retrieval:** The reranked strategy achieves the highest Recall@3, Recall@5, Precision@3, and Precision@5 among the evaluated strategies.

### Improvement Over Equal-Weight Hybrid Retrieval

Compared with Hybrid 1:1, the reranked strategy achieves:

| Metric | Absolute Improvement |
|---|---:|
| Recall@3 | +8.42 percentage points |
| Precision@3 | +4.77 percentage points |
| Recall@5 | +5.48 percentage points |
| Precision@5 | +2.15 percentage points |
| MRR@5 | +17.68 percentage points |

MRR@5 improves by approximately **30.8% relative to the Hybrid 1:1 baseline**.

### Result

Hybrid 1:1 with cross-encoder reranking is the leading retrieval configuration in this evaluation. It provides the strongest overall retrieval and ranking performance among the five strategies tested.

### Cross-Encoder Model Comparison

To investigate whether reranker model selection could further improve retrieval quality, two cross-encoder models were evaluated using identical hybrid 1:1 candidate pools.

#### Models Compared

1. **MS MARCO:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (existing production reranker).
2. **BGE:** `BAAI/bge-reranker-base` (alternative reranker).

#### Benchmark Methodology

- **Dataset:** `esg_technology_evaluation_30.json`
- **Evaluated questions:** 28 answerable questions.
- **Candidate generation:** Semantic search and full-text search, each retrieving up to 20 candidates.
- **Fusion:** Equal-weight Reciprocal Rank Fusion (RRF), with k = 60.
- **Comparison:** Both rerankers received the exact same fused candidate pool for each question.
- **Metrics:** Recall@3, Recall@5, and MRR@5.

The rerankers were evaluated independently to isolate the impact of model selection on ranking quality. Both models were evaluated against the same ground-truth relevance labels.

The MS MARCO benchmark results were also verified against the original retrieval evaluator, producing identical aggregate metrics. This confirmed the reproducibility of the benchmark baseline.

#### Full-Dataset Results

| Metric | MS MARCO | BGE |
|---|---:|---:|
| Recall@3 | **63.19%** | 54.51% |
| Recall@5 | **71.68%** | 65.70% |
| MRR@5 | **75.12%** | 62.56% |

#### Key Observations

1. **MS MARCO performs better overall:** It achieves higher Recall@3, Recall@5, and MRR@5 across the 28-question evaluation dataset.
2. **BGE improves selected difficult questions:** BGE performs better on questions such as ET21, where its first relevant chunk is ranked first compared with rank six for MS MARCO.
3. **Performance varies by question:** BGE improves some rankings but performs worse on other questions, including ET03, ET10, ET15, and ET16.
4. **ET28 remains challenging:** MS MARCO ranks relevant chunks at positions 12, 15, and 27, while BGE ranks them at positions 8, 12, and 27. Neither model retrieves a labeled relevant chunk in the top five.

#### Model Selection Decision

Based on the full-dataset results, the existing MS MARCO cross-encoder remains the selected production reranker.

Although BGE improves ranking for selected questions, its overall performance is lower across all three evaluation metrics. Replacing the existing model would therefore introduce a regression in the current benchmark.

BGE remains a useful experimental alternative for future evaluation.

The results also demonstrate that reranker selection alone cannot solve every retrieval failure. Further improvements should investigate candidate generation, query understanding, and ranking strategies for complex multi-aspect questions.

## 4. Candidate Recall Analysis

Candidate recall measures whether relevant chunks are available in the initial retrieval candidate pool, before Reciprocal Rank Fusion and cross-encoder reranking.

### Candidate Recall Results

| Metric | Recall |
|---|---:|
| Semantic Recall@20 | 85.51% |
| Full-text Recall@20 | 77.02% |
| Combined Union Recall@40 | **91.82%** |

### Key Observations

1. Semantic retrieval provides higher candidate coverage than full-text retrieval in this evaluation.
2. Combining semantic and full-text candidates increases coverage to 91.82%.
3. The combined candidate pool captures relevant chunks that either retrieval method may miss individually.
4. Candidate recall is not equivalent to final retrieval recall. A relevant chunk can be present in the candidate pool but still be ranked below the final top-K cutoff.

### Identified Retrieval Bottleneck

The combined candidate pool achieves 91.82% Recall@40, while the final reranked results achieve 71.68% Recall@5.

This difference indicates that candidate ranking and selection remain important areas for improvement.

However, candidate-generation failures also remain. A reranker cannot recover relevant chunks that are absent from its input candidate pool.

### Example Failure Cases

- **ET21:** Combined candidate recall is 71.43%, but final Recall@5 is 0%. This indicates both incomplete candidate coverage and a ranking problem.
- **ET28:** Combined candidate recall is 30%. The reranker comparison confirms that relevant chunks are present in the candidate pool but are ranked poorly. MS MARCO ranks them at positions 12, 15, and 27, while BGE ranks them at positions 8, 12, and 27. This demonstrates that ET28 has both candidate-generation and reranking limitations.

### Conclusion

Hybrid retrieval improves candidate coverage by combining semantic similarity and lexical matching. Cross-encoder reranking improves the ordering of retrieved candidates, but further improvements to candidate generation are needed for complex, multi-aspect questions.


## 5. Failure Analysis and Known Limitations

### Failure Analysis

The evaluation identified two questions with zero Recall@5:

| Question | Topic | Candidate Recall@40 | MS MARCO Recall@5 | BGE Recall@5 |
|---|---|---:|---:|---:|
| ET21 | Cloud and datacenter sustainability comparison | 71.43% | 0% | 28.57% |
| ET28 | Technology in workforce social and governance | 30.00% | 0% | 0% |

#### ET21 — Cloud and Datacenter Sustainability

The question requires comparing two related but distinct topics.

The combined candidate pool contains only 71.43% of the labeled relevant chunks. However, none of the relevant chunks appears in the final top five.

This indicates two improvement opportunities:

- Improve candidate coverage for multi-topic comparison questions.
- Improve ranking so relevant chunks from both topics appear near the top.

#### ET28 — Workforce Management and ESG

This question has two distinct retrieval limitations:

- Candidate generation retrieves only 30% of the labeled relevant chunks.
- Both rerankers fail to place the retrieved relevant chunks within the top five.

Improving candidate generation and reranking will therefore both be necessary.

### Known Limitations

1. **Evaluation dataset size:** The current dataset contains 30 questions, which is useful for initial benchmarking but insufficient to establish broad retrieval performance across different domains.
2. **Domain coverage:** The evaluation uses ESG and technology documents. Results may differ for other document types and industries.
3. **Ground-truth dependency:** Retrieval metrics depend on the quality and completeness of manually labeled relevant chunk IDs.
4. **Candidate-generation limitations:** Relevant chunks missing from the candidate pool cannot be recovered by reranking.
5. **Complex queries:** Multi-topic comparison questions remain challenging because they require evidence from multiple sections of a document.
6. **Evaluation scope:** This report measures retrieval quality, not the factual correctness, completeness, or faithfulness of generated answers.

### Future Improvements

- Expand the evaluation dataset with additional documents and question types.
- Investigate query expansion and multi-query retrieval for complex questions.
- Experiment with candidate pool sizes and retrieval configurations.
- Improve chunking and PDF text preprocessing.
- Evaluate answer quality using faithfulness, answer relevance, and context precision.
- Add regression evaluation to CI/CD as the evaluation framework matures.


## 6. Conclusion

The evaluation demonstrates that combining semantic search with full-text retrieval improves retrieval performance compared with semantic search alone.

Applying cross-encoder reranking to equal-weight hybrid retrieval further improves ranking quality.

The hybrid 1:1 + cross-encoder reranking strategy achieved the best overall results in the current evaluation:

- Recall@3: 63.19%
- Recall@5: 71.68%
- Precision@3: 38.10%
- Precision@5: 27.86%
- MRR@5: 75.12%

The combined candidate pool achieved 91.82% Recall@40, demonstrating the value of combining semantic and lexical retrieval.

However, complex multi-aspect questions remain challenging. Future work should focus on improving candidate generation, query handling, and retrieval coverage.

Based on the current evaluation, hybrid retrieval with cross-encoder reranking is selected as the leading retrieval configuration for further experimentation.

> These results represent an initial benchmark on a 30-question ESG evaluation dataset. They should not be interpreted as a guarantee of performance across other domains or datasets.
