import json
from pathlib import Path
from typing import Any

from src.data.memory_schema import Memory


def _read_json(path: str | Path) -> Any:
    """Read UTF-8 JSON and provide a clear error for a missing file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_memories(path: str | Path) -> list[Memory]:
    records = _read_json(path)
    if not isinstance(records, list):
        raise ValueError("Memory dataset must contain a JSON array")

    memories = [Memory.from_dict(record) for record in records]
    ids = [memory.memory_id for memory in memories]
    if len(ids) != len(set(ids)):
        raise ValueError("memory_id values must be unique")
    return memories


def load_queries(path: str | Path) -> list[dict[str, Any]]:
    queries = _read_json(path)
    if not isinstance(queries, list):
        raise ValueError("Evaluation dataset must contain a JSON array")

    required = {
        "query_id",
        "user_id",
        "query",
        "language",
        "session_id",
        "relevant_memory_ids",
    }
    seen_query_ids = set()

    for index, query in enumerate(queries):
        if not isinstance(query, dict):
            raise TypeError(f"Query at index {index} must be a JSON object")

        missing = required - query.keys()
        if missing:
            raise ValueError(
                f"Query at index {index} is missing: {sorted(missing)}"
            )

        for field in ("query_id", "user_id", "query", "language", "session_id"):
            value = query[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Query at index {index}: '{field}' must be a non-empty string"
                )

        query_id = query["query_id"].strip()
        if query_id in seen_query_ids:
            raise ValueError(f"Duplicate query_id: {query_id}")
        seen_query_ids.add(query_id)

        relevant_ids = query["relevant_memory_ids"]
        if not isinstance(relevant_ids, list) or not all(
            isinstance(memory_id, str) and memory_id.strip()
            for memory_id in relevant_ids
        ):
            raise ValueError(
                f"Query '{query_id}': relevant_memory_ids must be a list "
                "of non-empty strings"
            )

    return queries


def validate_query_memory_references(
    queries: list[dict[str, Any]], memories: list[Memory]
) -> None:
    """Ensure every ground-truth memory ID exists in the loaded memory set."""
    available_ids = {memory.memory_id for memory in memories}
    for query in queries:
        unknown_ids = set(query["relevant_memory_ids"]) - available_ids
        if unknown_ids:
            raise ValueError(
                f"Query '{query['query_id']}' references unknown memory IDs: "
                f"{sorted(unknown_ids)}"
            )
