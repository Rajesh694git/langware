import json
from pathlib import Path

import pytest

from src.data.dataset_loader import (
    load_memories,
    load_queries,
    validate_query_memory_references,
)

ROOT = Path(__file__).resolve().parents[1]


def test_sample_memories_load():
    memories = load_memories(ROOT / "data/raw/memories.json")
    assert len(memories) == 3
    assert memories[0].memory_id == "M001"
    assert memories[0].timestamp.tzinfo is not None


def test_sample_queries_load():
    queries = load_queries(ROOT / "data/evaluation/queries.json")
    assert len(queries) == 2
    assert queries[0]["query_id"] == "Q001"


def test_ground_truth_references_exist():
    memories = load_memories(ROOT / "data/raw/memories.json")
    queries = load_queries(ROOT / "data/evaluation/queries.json")
    validate_query_memory_references(queries, memories)


def test_duplicate_memory_ids_are_rejected(tmp_path):
    source = ROOT / "data/raw/memories.json"
    records = json.loads(source.read_text(encoding="utf-8"))
    records.append(records[0])
    path = tmp_path / "duplicate_memories.json"
    path.write_text(json.dumps(records), encoding="utf-8")

    with pytest.raises(ValueError, match="memory_id values must be unique"):
        load_memories(path)


def test_timezone_naive_timestamp_is_rejected():
    from src.data.memory_schema import Memory

    record = {
        "memory_id": "M-X",
        "user_id": "U-X",
        "content": "likes tea",
        "category": "preference",
        "language": "english",
        "session_id": "S-X",
        "timestamp": "2026-01-01T10:00:00",
    }
    with pytest.raises(ValueError, match="timezone offset"):
        Memory.from_dict(record)


def test_unknown_ground_truth_memory_id_is_rejected():
    memories = load_memories(ROOT / "data/raw/memories.json")
    queries = [{
        "query_id": "Q-X",
        "user_id": "U001",
        "query": "coffee?",
        "language": "english",
        "session_id": "S-X",
        "relevant_memory_ids": ["M-NOT-FOUND"],
    }]
    with pytest.raises(ValueError, match="unknown memory IDs"):
        validate_query_memory_references(queries, memories)
