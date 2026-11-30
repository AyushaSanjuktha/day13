import pandas as pd
import time
from pathlib import Path
from statistics import mean

from ai_project_skeleton.policy_rag import retrieve
from ai_project_skeleton.hybrid_search import hybrid_search
from ai_project_skeleton.cross_encoder_reranker import cross_encoder_search

df = pd.read_csv("data/evaluation/gold_queries.csv")

queries = df[
    df["answerable"].str.lower().str.strip() == "yes"
]["question"].tolist()

def benchmark(name, search_function):
    latencies = []

    for query in queries:
        start = time.perf_counter()

        search_function(query)

        end = time.perf_counter()
        latencies.append((end - start) * 1000)

    print(f"\n{name}")
    print(f"Average latency: {mean(latencies):.2f} ms")
    print(f"Total time: {sum(latencies) / 1000:.2f} seconds")


if __name__ == "__main__":
    benchmark(
        "Baseline Vector Search",
        lambda q: retrieve(q, top_k=5)
    )

    benchmark(
        "Hybrid Search",
        lambda q: hybrid_search(q, top_k=5)
    )

    benchmark(
        "Hybrid + Cross-Encoder",
        lambda q: cross_encoder_search(q, candidate_k=10, top_k=5)
    )