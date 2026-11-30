import csv
from pathlib import Path

from ai_project_skeleton.policy_rag import collection, retrieve


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

GOLD_FILE = PROJECT_ROOT / "data" / "evaluation" / "gold_queries.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

RESULT_FILE = OUTPUT_DIR / "baseline_v1_results.csv"
REPORT_FILE = OUTPUT_DIR / "baseline_v1_report.md"


def load_queries():

    with open(GOLD_FILE, "r", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def is_relevant(chunk, row):

    return (
        chunk["metadata"]["source"] == row["gold_doc"]
        and row["gold_phrase"] in chunk["text"]
    )


def evaluate_retrieval():

    queries = load_queries()

    # Get all stored chunks to calculate total relevant chunks
    stored = collection.get(
        include=["documents", "metadatas"]
    )

    all_chunks = [
        {
            "text": text,
            "metadata": metadata
        }
        for text, metadata in zip(
            stored["documents"],
            stored["metadatas"]
        )
    ]

    results = []

    hit_counts = {1: 0, 3: 0, 5: 0}
    reciprocal_ranks = []

    precision_scores = []
    recall_scores = []

    evaluated = 0

    print("\n========== BASELINE V1 RETRIEVAL EVALUATION ==========")

    for row in queries:

        if row["answerable"].lower() != "yes":
            continue

        evaluated += 1

        question = row["question"]

        # Retrieve top 5 chunks
        retrieved = retrieve(question, top_k=5)

        relevant = [
            is_relevant(chunk, row)
            for chunk in retrieved
        ]

        # Calculate Hit Rate@1, @3 and @5
        for k in [1, 3, 5]:

            if any(relevant[:k]):
                hit_counts[k] += 1

        # Calculate Reciprocal Rank
        first_relevant_rank = next(
            (
                index + 1
                for index, is_match in enumerate(relevant)
                if is_match
            ),
            None
        )

        reciprocal_rank = (
            1 / first_relevant_rank
            if first_relevant_rank is not None
            else 0
        )

        reciprocal_ranks.append(reciprocal_rank)

        # Calculate Precision@5
        precision = sum(relevant) / 5

        precision_scores.append(precision)

        # Count all relevant chunks in the collection
        total_relevant = sum(
            1 for chunk in all_chunks
            if is_relevant(chunk, row)
        )

        # Calculate Recall@5
        recall = (
            sum(relevant) / total_relevant
            if total_relevant > 0
            else 0
        )

        recall_scores.append(recall)

        results.append({
            "id": row["id"],
            "question": question,
            "gold_doc": row["gold_doc"],
            "gold_phrase": row["gold_phrase"],
            "retrieved_chunk_ids": "; ".join(
                chunk["chunk_id"] for chunk in retrieved
            ),
            "retrieved_sources": "; ".join(
                chunk["metadata"]["source"]
                for chunk in retrieved
            ),
            "relevant_ranks": "; ".join(
                str(index + 1)
                for index, match in enumerate(relevant)
                if match
            ),
            "first_relevant_rank": first_relevant_rank or "",
            "hit_at_1": int(any(relevant[:1])),
            "hit_at_3": int(any(relevant[:3])),
            "hit_at_5": int(any(relevant[:5])),
            "reciprocal_rank": reciprocal_rank,
            "precision_at_5": precision,
            "recall_at_5": recall
        })

        print(
            f'{row["id"]}: '
            f'First relevant rank = {first_relevant_rank}'
        )

    # Calculate aggregate metrics
    hit_rate_1 = hit_counts[1] / evaluated
    hit_rate_3 = hit_counts[3] / evaluated
    hit_rate_5 = hit_counts[5] / evaluated

    mrr = sum(reciprocal_ranks) / evaluated

    precision_at_5 = sum(precision_scores) / evaluated
    recall_at_5 = sum(recall_scores) / evaluated

    metrics = {
        "Total answerable queries": evaluated,
        "Hit Rate@1": hit_rate_1,
        "Hit Rate@3": hit_rate_3,
        "Hit Rate@5": hit_rate_5,
        "MRR": mrr,
        "Precision@5": precision_at_5,
        "Recall@5": recall_at_5
    }

    # Save individual query results
    with open(
        RESULT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    # Save Markdown report
    report = [
        "# Baseline v1 Retrieval Evaluation",
        "",
        "## Dataset",
        f"- Answerable queries evaluated: {evaluated}",
        f"- Total stored chunks: {len(all_chunks)}",
        "",
        "## Retrieval Metrics"
    ]

    for name, value in metrics.items():

        if isinstance(value, float):
            report.append(f"- {name}: {value:.4f}")
        else:
            report.append(f"- {name}: {value}")

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n========== BASELINE METRICS ==========")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}" if isinstance(value, float)
              else f"{name}: {value}")

    print("\nCSV saved:", RESULT_FILE)
    print("Report saved:", REPORT_FILE)


if __name__ == "__main__":
    evaluate_retrieval()
    