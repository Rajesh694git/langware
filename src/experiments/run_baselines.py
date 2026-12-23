from pathlib import Path

from src.data.dataset_loader import load_memories, load_queries
from src.evaluation.metrics import precision_at_k, recall_at_k, f1_score
from src.retrieval.keyword_retriever import KeywordRetriever

ROOT = Path(__file__).resolve().parents[2]


def evaluate_keyword_baseline():
    memories = load_memories(ROOT / "data/raw/memories.json")
    queries = load_queries(ROOT / "data/evaluation/queries.json")
    retriever = KeywordRetriever(memories)

    rows = []
    for query in queries:
        results = retriever.retrieve(query["query"], query["user_id"], top_k=5)
        ranked_ids = [memory_id for memory_id, _ in results]
        relevant = set(query["relevant_memory_ids"])
        p = precision_at_k(ranked_ids, relevant, k=5)
        r = recall_at_k(ranked_ids, relevant, k=5)
        rows.append((query["query_id"], p, r, f1_score(p, r), ranked_ids))

    for query_id, precision, recall, f1, ranked_ids in rows:
        print(f"{query_id}: P@5={precision:.3f}, R@5={recall:.3f}, "
              f"F1={f1:.3f}, ranking={ranked_ids}")


if __name__ == "__main__":
    evaluate_keyword_baseline()
