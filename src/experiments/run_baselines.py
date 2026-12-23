import argparse
import json
from pathlib import Path
from statistics import mean

from src.data.dataset_loader import (
    load_memories,
    load_queries,
    validate_query_memory_references,
)
from src.evaluation.metrics import precision_at_k, recall_at_k, f1_score
from src.retrieval.keyword_retriever import KeywordRetriever
from src.retrieval.semantic_retriever import SemanticRetriever

ROOT = Path(__file__).resolve().parents[2]


def evaluate_retriever(name, retriever, queries, memories, top_k):
    per_query = []
    for query in queries:
        user_memory_count = sum(
            memory.user_id == query["user_id"] for memory in memories
        )
        k = min(top_k, user_memory_count)
        if k == 0:
            continue

        results = retriever.retrieve(query["query"], query["user_id"], top_k=k)
        ranked_ids = [memory_id for memory_id, _ in results]
        relevant = set(query["relevant_memory_ids"])

        precision = precision_at_k(ranked_ids, relevant, k)
        recall = recall_at_k(ranked_ids, relevant, k)
        per_query.append({
            "query_id": query["query_id"],
            "precision_at_k": precision,
            "recall_at_k": recall,
            "f1": f1_score(precision, recall),
            "ranked_memory_ids": ranked_ids,
            "k": k,
        })

    if not per_query:
        raise ValueError(f"No evaluable queries for retriever: {name}")

    return {
        "retriever": name,
        "query_count": len(per_query),
        "macro_precision": mean(row["precision_at_k"] for row in per_query),
        "macro_recall": mean(row["recall_at_k"] for row in per_query),
        "macro_f1": mean(row["f1"] for row in per_query),
        "per_query": per_query,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare lexical and multilingual semantic retrieval."
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--model", default="intfloat/multilingual-e5-small")
    parser.add_argument("--output", default="outputs/baseline_results.json")
    args = parser.parse_args()

    if args.top_k <= 0:
        parser.error("--top-k must be positive")

    memories = load_memories(ROOT / "data/raw/memories.json")
    queries = load_queries(ROOT / "data/evaluation/queries.json")
    validate_query_memory_references(queries, memories)

    keyword = KeywordRetriever(memories)
    semantic = SemanticRetriever(memories, model_name=args.model)

    experiments = [
        evaluate_retriever("keyword", keyword, queries, memories, args.top_k),
        evaluate_retriever("semantic", semantic, queries, memories, args.top_k),
    ]
    result = {
        "model": args.model,
        "top_k": args.top_k,
        "dataset_note": "Synthetic smoke-test data; not research evidence.",
        "experiments": experiments,
    }

    output_path = ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Synthetic smoke-test data only; do not report as research results.")
    for item in experiments:
        print(
            f'{item["retriever"]:>8} | P={item["macro_precision"]:.3f} '
            f'R={item["macro_recall"]:.3f} F1={item["macro_f1"]:.3f}'
        )
    print(f"Detailed results: {output_path}")


if __name__ == "__main__":
    main()
