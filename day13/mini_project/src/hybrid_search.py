import re
from rank_bm25 import BM25Okapi

from ai_project_skeleton.policy_rag import collection, retrieve
def tokenize(text):
    """Convert text into lowercase words."""
    return re.findall(r"\b\w+\b", text.lower())


def build_bm25():
    """Build BM25 index using existing policy chunks."""
    documents = collection.get(include=["documents", "metadatas"])

    texts = documents["documents"]
    metadatas = documents["metadatas"]
    ids = documents["ids"]

    tokenized_docs = [tokenize(text) for text in texts]

    bm25 = BM25Okapi(tokenized_docs)

    return bm25, texts, metadatas, ids
def bm25_search(query, bm25, texts, metadatas, ids, top_k=5):
    """Retrieve policy chunks using BM25 keyword search."""

    query_tokens = tokenize(query)

    scores = bm25.get_scores(query_tokens)

    ranked_indices = scores.argsort()[::-1][:top_k]

    results = []

    for index in ranked_indices:
        if scores[index] <= 0:
            continue

        results.append({
            "chunk_id": ids[index],
            "text": texts[index],
            "metadata": metadatas[index],
            "score": float(scores[index])
        })

    return results
def reciprocal_rank_fusion(vector_results, bm25_results, k=60, top_k=5):
    """Combine vector and BM25 rankings using RRF."""

    scores = {}
    documents = {}

    for ranking in [vector_results, bm25_results]:
        for rank, result in enumerate(ranking, start=1):
            chunk_id = result["chunk_id"]

            scores[chunk_id] = scores.get(chunk_id, 0) + (
                1 / (k + rank)
            )

            documents[chunk_id] = result

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )[:top_k]

    fused_results = []

    for chunk_id in ranked_ids:
        result = documents[chunk_id].copy()
        result["rrf_score"] = scores[chunk_id]
        fused_results.append(result)

    return fused_results
def hybrid_search(query, top_k=5):
    """Perform hybrid search using vector search, BM25, and RRF."""

    bm25, texts, metadatas, ids = build_bm25()

    # Vector search
    vector_results = retrieve(query, top_k=top_k)

    # BM25 keyword search
    keyword_results = bm25_search(
        query, bm25, texts, metadatas, ids, top_k=top_k
    )

    # Combine both rankings
    results = reciprocal_rank_fusion(
        vector_results,
        keyword_results,
        top_k=top_k
    )

    return results
if __name__ == "__main__":
    query = "How many casual leave days are allowed per year?"

    results = hybrid_search(query, top_k=5)

    print("\n========== HYBRID SEARCH RESULTS ==========")

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"RRF Score: {result['rrf_score']:.6f}")
        print(f"Text: {result['text']}")