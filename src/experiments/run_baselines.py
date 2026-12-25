import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import mean

from src.data.dataset_loader import load_memories, load_queries, validate_query_memory_references
from src.evaluation.metrics import precision_at_k, recall_at_k, f1_score
from src.retrieval.keyword_retriever import KeywordRetriever
from src.retrieval.semantic_retriever import SemanticRetriever
from src.retrieval.language_aware_retriever import LanguageAwareSemanticRetriever

ROOT = Path(__file__).resolve().parents[2]


def evaluate_retriever(name, retriever, queries, memories, top_k):
    per_query = []
    skipped_no_evidence = 0
    for query in queries:
        relevant = set(query["relevant_memory_ids"])
        if not relevant:
            skipped_no_evidence += 1
            continue
        query_timestamp = datetime.fromisoformat(query["query_timestamp"].replace("Z", "+00:00"))
        eligible_memory_count = sum(
            memory.user_id == query["user_id"] and memory.timestamp < query_timestamp
            for memory in memories
        )
        k = min(top_k, eligible_memory_count)
        if k == 0:
            continue
        kwargs = {}
        if name == "metadata_conditioned_semantic":
            kwargs = {
                "query_language": query["language"],
                "query_script": query["script"],
            }
        results = retriever.retrieve(
            query["query"], query["user_id"], top_k=k,
            before_timestamp=query_timestamp, **kwargs
        )
        ranked_ids = [memory_id for memory_id, _ in results]
        precision = precision_at_k(ranked_ids, relevant, k)
        recall = recall_at_k(ranked_ids, relevant, k)
        per_query.append({
            "query_id": query["query_id"],
            "question_type": query["query_type"],
            "precision_at_k": precision,
            "recall_at_k": recall,
            "f1": f1_score(precision, recall),
            "ranked_memory_ids": ranked_ids,
            "relevant_memory_ids": sorted(relevant),
            "k": k,
        })
    if not per_query:
        raise ValueError(f"No evidence-bearing queries for retriever: {name}")

    by_type = {}
    for question_type in sorted({row["question_type"] for row in per_query}):
        rows = [row for row in per_query if row["question_type"] == question_type]
        by_type[question_type] = {
            "query_count": len(rows),
            "macro_precision": mean(row["precision_at_k"] for row in rows),
            "macro_recall": mean(row["recall_at_k"] for row in rows),
            "macro_f1": mean(row["f1"] for row in rows),
        }
    return {
        "retriever": name,
        "query_count": len(per_query),
        "skipped_no_evidence_count": skipped_no_evidence,
        "macro_precision": mean(row["precision_at_k"] for row in per_query),
        "macro_recall": mean(row["recall_at_k"] for row in per_query),
        "macro_f1": mean(row["f1"] for row in per_query),
        "by_question_type": by_type,
        "per_query": per_query,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare keyword, multilingual semantic and metadata-conditioned retrieval.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--model", default="intfloat/multilingual-e5-small")
    parser.add_argument("--output", default="outputs/baseline_results.json")
    parser.add_argument("--memories", default="data/raw/memories.json")
    parser.add_argument("--queries", default="data/evaluation/queries.json")
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k must be positive")

    memories = load_memories(ROOT / args.memories)
    queries = load_queries(ROOT / args.queries)
    validate_query_memory_references(queries, memories)
    experiments = [
        evaluate_retriever("keyword", KeywordRetriever(memories), queries, memories, args.top_k),
        evaluate_retriever("semantic", SemanticRetriever(memories, model_name=args.model), queries, memories, args.top_k),
        evaluate_retriever("metadata_conditioned_semantic", LanguageAwareSemanticRetriever(memories, model_name=args.model), queries, memories, args.top_k),
    ]
    result = {
        "model": args.model,
        "top_k": args.top_k,
        "memory_count": len(memories),
        "query_count": len(queries),
        "dataset_note": (
            "Human-authored synthetic pilot; exploratory only, not research evidence."
            if "tanglish_pilot" in str(args.memories)
            else "Use the dataset manifest to establish source and evaluation scope."
        ),
        "experiments": experiments,
    }
    output_path = ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Memories: {len(memories)} | Queries: {len(queries)}")
    for item in experiments:
        print(
            f'{item["retriever"]:>30} | P={item["macro_precision"]:.3f} '
            f'R={item["macro_recall"]:.3f} F1={item["macro_f1"]:.3f}'
        )
    print(f"Detailed results: {output_path}")


if __name__ == "__main__":
    main()
