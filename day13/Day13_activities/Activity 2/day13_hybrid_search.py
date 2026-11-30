from pathlib import Path
import re
import chromadb

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from ai_project_skeleton.embedding_utils import embed


# 1. Load documents
DATA_DIR = Path("data/day13_test")

documents = []

for file_path in sorted(DATA_DIR.glob("*.md")):
    documents.append({
        "source": file_path.name,
        "text": file_path.read_text(encoding="utf-8")
    })


# 2. Create fixed-size chunks (500 characters)
chunks = []

for doc in documents:
    text = doc["text"]

    for i in range(0, len(text), 500):
        chunk = text[i:i + 500]

        chunks.append({
            "id": f"{doc['source']}_fixed_{i // 500}",
            "text": chunk,
            "source": doc["source"]
        })

print("Total chunks:", len(chunks))


# 3. Generate embeddings (uses existing cache)
chunk_embeddings = embed([c["text"] for c in chunks])


# 4. Create vector database
client = chromadb.Client()

collection = client.create_collection(
    name="day13_hybrid"
)

collection.add(
    ids=[c["id"] for c in chunks],
    documents=[c["text"] for c in chunks],
    embeddings=chunk_embeddings,
    metadatas=[{"source": c["source"]} for c in chunks]
)


# 5. Prepare BM25 keyword search
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


tokenized_corpus = [
    tokenize(c["text"]) for c in chunks
]

bm25 = BM25Okapi(tokenized_corpus)


# 6. Load cross-encoder
print("\nLoading cross-encoder model...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

print("Cross-encoder ready!")


# 7. Test queries
queries = [
    "What is artificial intelligence and how does it work?",
    "How do vector databases store and retrieve information?",
    "What is machine learning and what are its applications?",
    "How are embeddings used to measure text similarity?",
    "What is retrieval augmented generation and how does it work?"
]


# Expected relevant source for each query.
# This is our simple ground-truth relevance mapping.
relevant_sources = [
    {"ai_fundamentals.md"},
    {"rag_systems.md"},
    {"ai_fundamentals.md"},
    {"rag_systems.md"},
    {"rag_systems.md"}
]


# 8. Vector search
def vector_search(query, query_embedding, top_k=10):

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, len(chunks))
    )

    return results["ids"][0]


# 9. BM25 search
def bm25_search(query, top_k=10):

    scores = bm25.get_scores(tokenize(query))

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    return [
        chunks[i]["id"]
        for i in ranked_indices[:top_k]
    ]


# 10. Reciprocal Rank Fusion
def reciprocal_rank_fusion(
    vector_results,
    bm25_results,
    k=60
):

    scores = {}

    for ranking in [vector_results, bm25_results]:

        for rank, doc_id in enumerate(ranking, start=1):

            scores[doc_id] = (
                scores.get(doc_id, 0) +
                1 / (k + rank)
            )

    return sorted(
        scores,
        key=scores.get,
        reverse=True
    )


# 11. Cross-encoder reranking
def rerank(query, candidate_ids):

    chunk_lookup = {
        c["id"]: c["text"] for c in chunks
    }

    pairs = [
        (query, chunk_lookup[doc_id])
        for doc_id in candidate_ids
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(candidate_ids, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [doc_id for doc_id, score in ranked]


# 12. Evaluation metrics
def evaluate(results, relevant):

    hits_at_3 = 0
    reciprocal_ranks = []

    for i, ranking in enumerate(results):

        relevant_rank = None

        for rank, doc_id in enumerate(ranking, start=1):

            source = next(
                c["source"] for c in chunks
                if c["id"] == doc_id
            )

            if source in relevant[i]:
                relevant_rank = rank
                break

        # Hit Rate@3
        if relevant_rank is not None and relevant_rank <= 3:
            hits_at_3 += 1

        # Mean Reciprocal Rank
        if relevant_rank is not None:
            reciprocal_ranks.append(1 / relevant_rank)
        else:
            reciprocal_ranks.append(0)

    hit_rate = hits_at_3 / len(results)
    mrr = sum(reciprocal_ranks) / len(results)

    return hit_rate, mrr


# 13. Run all retrieval methods
all_results = {
    "Vector only": [],
    "BM25 only": [],
    "Hybrid (RRF)": [],
    "Hybrid + Cross-Encoder": []
}

print("\nStarting retrieval comparison...")

query_embeddings = embed(queries)

for i, query in enumerate(queries):

    print(f"\nQuery {i + 1}: {query}")

    vector_results = vector_search(
        query,
        query_embeddings[i]
    )

    bm25_results = bm25_search(query)

    hybrid_results = reciprocal_rank_fusion(
        vector_results,
        bm25_results
    )

    reranked_results = rerank(
        query,
        hybrid_results[:10]
    )

    all_results["Vector only"].append(vector_results)
    all_results["BM25 only"].append(bm25_results)
    all_results["Hybrid (RRF)"].append(hybrid_results)
    all_results["Hybrid + Cross-Encoder"].append(
        reranked_results
    )

    print("\nTop 3 Results:")

    for method, results in [
        ("Vector", vector_results),
        ("BM25", bm25_results),
        ("Hybrid", hybrid_results),
        ("Reranked", reranked_results)
    ]:

        print(f"\n{method}:")

        for doc_id in results[:3]:
            print(" ", doc_id)


# 14. Print evaluation results
print("\n" + "=" * 60)
print("FINAL EVALUATION")
print("=" * 60)

for method, results in all_results.items():

    hit_rate, mrr = evaluate(
        results,
        relevant_sources
    )

    print(f"\n{method}")
    print(f"Hit Rate@3: {hit_rate:.2f}")
    print(f"MRR: {mrr:.4f}")


print("\nHybrid search and reranking completed!")