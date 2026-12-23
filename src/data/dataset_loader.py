import json
from pathlib import Path
from typing import Any

from src.data.memory_schema import Memory


def load_memories(path: str | Path) -> list[Memory]:
    with Path(path).open("r", encoding="utf-8") as file:
        records = json.load(file)

    memories = [Memory.from_dict(record) for record in records]
    ids = [memory.memory_id for memory in memories]
    if len(ids) != len(set(ids)):
        raise ValueError("memory_id values must be unique")
    return memories


def load_queries(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as file:
        queries = json.load(file)

    required = {"query_id", "user_id", "query", "language", "session_id",
                "relevant_memory_ids"}
    for index, query in enumerate(queries):
        missing = required - query.keys()
        if missing:
            raise ValueError(f"Query at index {index} is missing: {sorted(missing)}")
    return queries
