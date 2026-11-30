from sentence_transformers import CrossEncoder

from ai_project_skeleton.hybrid_search import hybrid_search

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

model = CrossEncoder(MODEL_NAME)

print("Cross-Encoder model loaded successfully!")
def rerank_results(query, results, top_k=5):
    """Rerank retrieved chunks using a Cross-Encoder."""

    pairs = [
        (query, result["text"])
        for result in results
    ]

    scores = model.predict(pairs)

    for result, score in zip(results, scores):
        result["rerank_score"] = float(score)

    reranked_results = sorted(
        results,
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return reranked_results[:top_k]
def cross_encoder_search(query, candidate_k=10, top_k=5):
    """Retrieve candidates using hybrid search and rerank them."""

    # Retrieve more candidates than the final result count
    candidates = hybrid_search(query, top_k=candidate_k)

    # Rerank candidates using Cross-Encoder
    results = rerank_results(
        query,
        candidates,
        top_k=top_k
    )

    return results
if __name__ == "__main__":
    query = "How many casual leave days are allowed per year?"

    results = cross_encoder_search(query)

    print("\n========== CROSS-ENCODER RESULTS ==========")

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Rerank Score: {result['rerank_score']:.4f}")
        print(f"Text: {result['text']}")