import pandas as pd
from pathlib import Path

from ai_project_skeleton.cross_encoder_reranker import cross_encoder_search
# Load labelled evaluation queries
DATASET_PATH = Path("data/evaluation/gold_queries.csv")

df = pd.read_csv(DATASET_PATH)

# Select answerable questions
answerable_df = df[
    df["answerable"].str.lower().str.strip() == "yes"
].copy()

print("========== CROSS-ENCODER EVALUATION ==========")
print(f"Total queries: {len(df)}")
print(f"Answerable queries: {len(answerable_df)}")  
def evaluate_retrieval():
    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_5 = 0
    reciprocal_ranks = []
    precision_scores = []
    recall_scores = []

    for _, row in answerable_df.iterrows():
        query = row["question"]
        gold_doc = row["gold_doc"]
        gold_phrase = row["gold_phrase"]

        results = cross_encoder_search(
            query,
            candidate_k=10,
            top_k=5
        )

        relevant_ranks = []

        for rank, result in enumerate(results, start=1):
            if (
                gold_doc in result["metadata"]["source"]
                and gold_phrase.lower() in result["text"].lower()
            ):
                relevant_ranks.append(rank)

        if relevant_ranks:
            first_rank = min(relevant_ranks)

            if first_rank <= 1:
                hits_at_1 += 1
            if first_rank <= 3:
                hits_at_3 += 1
            if first_rank <= 5:
                hits_at_5 += 1

            reciprocal_ranks.append(1 / first_rank)
        else:
            reciprocal_ranks.append(0)

        relevant_count = len(relevant_ranks)

        precision_scores.append(relevant_count / 5)
        recall_scores.append(
            1 if relevant_count > 0 else 0
        )

    total = len(answerable_df)

    print("\n========== CROSS-ENCODER METRICS ==========")
    print(f"Hit Rate@1: {hits_at_1 / total:.4f}")
    print(f"Hit Rate@3: {hits_at_3 / total:.4f}")
    print(f"Hit Rate@5: {hits_at_5 / total:.4f}")
    print(f"MRR: {sum(reciprocal_ranks) / total:.4f}")
    print(f"Precision@5: {sum(precision_scores) / total:.4f}")
    print(f"Recall@5: {sum(recall_scores) / total:.4f}")


if __name__ == "__main__":
    evaluate_retrieval()