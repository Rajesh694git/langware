import json
from datetime import datetime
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


def _parse_aware_timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str):
        raise TypeError(f"'{field}' must be an ISO-8601 string")
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"'{field}' must be a valid ISO-8601 datetime") from error
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError(f"'{field}' must include a timezone offset")
    return timestamp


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
        "query_id", "user_id", "query", "language", "script",
        "session_id", "query_timestamp", "query_type", "relevant_memory_ids",
    }
    seen_query_ids = set()

    for index, query in enumerate(queries):
        if not isinstance(query, dict):
            raise TypeError(f"Query at index {index} must be a JSON object")
        missing = required - query.keys()
        if missing:
            raise ValueError(f"Query at index {index} is missing: {sorted(missing)}")

        for field in (
            "query_id", "user_id", "query", "language", "script",
            "session_id", "query_type",
        ):
            value = query[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Query at index {index}: '{field}' must be a non-empty string"
                )

        query_id = query["query_id"].strip()
        if query_id in seen_query_ids:
            raise ValueError(f"Duplicate query_id: {query_id}")
        seen_query_ids.add(query_id)
        _parse_aware_timestamp(query["query_timestamp"], "query_timestamp")

        relevant_ids = query["relevant_memory_ids"]
        if (
            not isinstance(relevant_ids, list)
            or not all(isinstance(memory_id, str) and memory_id.strip()
                       for memory_id in relevant_ids)
        ):
            raise ValueError(
                f"Query '{query_id}': relevant_memory_ids must be a list "
                "of non-empty strings"
            )
        if len(relevant_ids) != len(set(relevant_ids)):
            raise ValueError(
                f"Query '{query_id}': relevant_memory_ids must not contain duplicates"
            )

    return queries


def validate_query_memory_references(
    queries: list[dict[str, Any]], memories: list[Memory]
) -> None:
    """Validate relevance labels and enforce chronological cross-session recall."""
    memories_by_id = {memory.memory_id: memory for memory in memories}

    for query in queries:
        query_id = query["query_id"]
        query_time = _parse_aware_timestamp(
            query["query_timestamp"], "query_timestamp"
        )
        for memory_id in query["relevant_memory_ids"]:
            memory = memories_by_id.get(memory_id)
            if memory is None:
                raise ValueError(
                    f"Query '{query_id}' references unknown memory ID: {memory_id}"
                )
            if memory.user_id != query["user_id"]:
                raise ValueError(
                    f"Query '{query_id}' references memory '{memory_id}' "
                    "belonging to another user"
                )
            if memory.session_id == query["session_id"]:
                raise ValueError(
                    f"Query '{query_id}' must reference an earlier, different session"
                )
            if memory.timestamp >= query_time:
                raise ValueError(
                    f"Query '{query_id}' references memory '{memory_id}' "
                    "that is not earlier than the query"
                )
