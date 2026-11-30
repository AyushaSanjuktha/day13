# Evaluated RAG Assistant

An AI-powered Retrieval-Augmented Generation (RAG) assistant that answers questions using HR and IT policy documents. The project focuses on improving retrieval quality through Hybrid Search and Cross-Encoder Reranking, with performance measured using a labelled evaluation dataset.

## 1. Project Overview

The assistant retrieves relevant information from policy documents and generates answers with source citations.

If the requested information is unavailable in the documents, it refuses to answer instead of generating unsupported information.

## 2. Technologies Used

- Python
- Google Gemini API
- Gemini Embedding Model (`gemini-embedding-001`)
- ChromaDB
- BM25 (`rank-bm25`)
- Sentence Transformers
- Cross-Encoder (`ms-marco-MiniLM-L-6-v2`)
- Pytest
- UV Package Manager

## 3. Key Features

- Policy document ingestion and chunking
- Vector-based semantic search
- Hybrid Search combining BM25 and vector retrieval
- Reciprocal Rank Fusion (RRF)
- Cross-Encoder reranking
- Answers with source citations
- Refusal for unsupported questions
- Retrieval and answer evaluation
- Performance benchmarking
- Unit tests using a fake LLM

## 4. Dataset

The project uses two policy documents:

- HR Leave Policy
- IT Policy

The evaluation dataset contains 30 labelled questions:

- 24 answerable questions
- 6 unanswerable questions

## 5. Retrieval Evaluation

| Metric | Baseline | Hybrid | Hybrid + Cross-Encoder |
|---|---:|---:|---:|
| Hit Rate@1 | 100% | 95.83% | 100% |
| Hit Rate@3 | 100% | 100% | 100% |
| Hit Rate@5 | 100% | 100% | 100% |
| MRR | 100% | 97.22% | 100% |
| Precision@5 | 20.83% | 20.83% | 20.83% |
| Recall@5 | 100% | 100% | 100% |

## 6. Answer Evaluation

| Metric | Result |
|---|---:|
| Original exact-match answer correctness | 45.83% |
| Corrected rule-based answer correctness | 100% |
| Citation accuracy | 100% |
| Correct refusal | 100% |

Note: The corrected answer score uses question-specific regex rules. Citation accuracy and refusal are also evaluated using simple checks, not an independent semantic evaluator.

## 7. Performance Benchmark

| Retrieval Method | Average Latency |
|---|---:|
| Baseline Vector Search | 72.18 ms |
| Hybrid Search | 79.58 ms |
| Hybrid + Cross-Encoder | 189.10 ms |

Measurements cover retrieval and reranking only, excluding LLM answer generation. Embeddings were served from cache during benchmarking.

## 8. Installation and Setup

Clone the repository:

```bash
git clone <your-github-repository-url>
cd ai-project-skeleton
```

Install dependencies:

```bash
uv sync
```

Create a `.env` file in the project root and add your Gemini API key:

```env
GEMINI_API_KEY=your_api_key_here
```

Never upload your `.env` file to GitHub.

## 9. Running the Project

Run the evaluation scripts:

```bash
uv run python src/ai_project_skeleton/day14_evaluation.py
```

```bash
uv run python src/ai_project_skeleton/hybrid_evaluation.py
```

```bash
uv run python src/ai_project_skeleton/cross_encoder_evaluation.py
```

Run the performance benchmark:

```bash
uv run python src/ai_project_skeleton/performance_benchmark.py
```

Run unit tests:

```bash
uv run pytest tests/ -v
```

## 10. Project Structure

```text
day13/
├── data/
│   ├── policies/
│   └── evaluation/
├── src/
│   └── ai_project_skeleton/
├── tests/
├── outputs/
├── docs/


## 11. Unit Testing

Three unit tests were successfully executed:

- Refusal when no retrieval results are found.
- Refusal when the retrieval score is below the threshold.
- Answer generation using a mocked Gemini response.

Test result: **3 passed**.

## 12. Conclusion

This project demonstrates the development and evaluation of a RAG-based policy assistant. It compares vector retrieval, Hybrid Search, and Cross-Encoder reranking using retrieval metrics and latency measurements.

The results show that Cross-Encoder reranking restored Hit Rate@1 and MRR to 100% after Hybrid Search reduced them slightly, although it increased retrieval latency.

The project highlights the trade-off between retrieval quality and computational efficiency.