import chromadb
from ai_project_skeleton.embedding_utils import embed


# 1. Access existing Day 12 ChromaDB collection
client = chromadb.PersistentClient(path=".chroma")

collection = client.get_collection(
    name="day12_documents"
)

print("Collection loaded successfully!")
print("Total documents:", collection.count())


# 2. Create 10 labelled test questions
queries = [
    "What is artificial intelligence and what are its applications?",
    "How does machine learning learn patterns from data?",
    "What is deep learning and how does it use neural networks?",
    "How do embeddings represent text as numerical vectors?",
    "How does a vector database perform similarity search?",
    "What is retrieval augmented generation and how does it work?",
    "What are the main applications of natural language processing?",
    "How is Python used in programming and automation?",
    "What is cloud computing and what are its benefits?",
    "How does SQL interact with relational databases?"
]


# 3. Manually labelled relevant document IDs
relevant_docs = [
    {"artificial_intelligence"},
    {"machine_learning"},
    {"deep_learning", "neural_networks"},
    {"embeddings"},
    {"vector_database", "chromadb"},
    {"rag"},
    {"nlp"},
    {"python"},
    {"cloud_computing"},
    {"sql", "database"}
]


# 4. Generate query embeddings
query_embeddings = embed(queries)


# 5. Retrieve top-5 results for each question
all_results = []

for i, query in enumerate(queries):

    results = collection.query(
        query_embeddings=[query_embeddings[i]],
        n_results=5
    )

    retrieved_ids = results["ids"][0]

    all_results.append(retrieved_ids)


# 6. Calculate Hit Rate@k and MRR@k
def evaluate(results, relevant_labels, k):

    hits = 0
    reciprocal_ranks = []

    for retrieved, relevant in zip(results, relevant_labels):

        top_k = retrieved[:k]

        first_relevant_rank = None

        for rank, doc_id in enumerate(top_k, start=1):

            if doc_id in relevant:
                first_relevant_rank = rank
                break

        if first_relevant_rank is not None:
            hits += 1
            reciprocal_ranks.append(1 / first_relevant_rank)
        else:
            reciprocal_ranks.append(0)

    hit_rate = hits / len(results)

    mrr = sum(reciprocal_ranks) / len(results)

    return hit_rate, mrr


# 7. Compare k=3 and k=5
print("\n" + "=" * 60)
print("HIT RATE AND MRR EVALUATION")
print("=" * 60)

for k in [3, 5]:

    hit_rate, mrr = evaluate(
        all_results,
        relevant_docs,
        k
    )

    print(f"\nk = {k}")
    print(f"Hit Rate@{k}: {hit_rate:.2f}")
    print(f"MRR@{k}: {mrr:.4f}")


# 8. Display individual query results
print("\n" + "=" * 60)
print("INDIVIDUAL QUERY RESULTS")
print("=" * 60)

for i, query in enumerate(queries):

    print(f"\nQ{i + 1}: {query}")
    print("Relevant:", relevant_docs[i])
    print("Retrieved:", all_results[i])


print("\nEvaluation completed successfully!")