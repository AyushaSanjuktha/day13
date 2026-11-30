# Performance Benchmark Report

## Objective
Compare the retrieval latency of three RAG approaches using 24 answerable queries.

## Results

| Method | Average Latency (ms) | Total Time (seconds) |
|---|---:|---:|
| Baseline Vector Search | 72.18 | 1.73 |
| Hybrid Search | 79.58 | 1.91 |
| Hybrid + Cross-Encoder | 189.10 | 4.54 |

## Observations
1. Baseline vector search had the lowest latency.
2. Hybrid search introduced a small latency increase.
3. Cross-Encoder reranking increased latency but achieved Hit Rate@1 of 100%.
4. Embeddings were served from cache during benchmarking.
5. Measurements cover retrieval and reranking only, excluding LLM answer generation.

## Conclusion
Hybrid retrieval and Cross-Encoder reranking improve retrieval capabilities, but they introduce additional computational overhead. The choice depends on the required balance between retrieval quality and response speed.