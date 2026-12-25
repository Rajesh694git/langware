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
    assert memories[0].source_text == "Enakku coffee romba pidikkum."
    assert memories[0].language == "ta-en"
    assert memories[0].timestamp.tzinfo is not None


def test_sample_queries_load():
    queries = load_queries(ROOT / "data/evaluation/queries.json")
    assert len(queries) == 2
    assert queries[0]["query_id"] == "Q001"
    assert queries[0]["query_type"] == "mixed_language_sources"


def test_ground_truth_references_are_cross_session_and_chronological():
    memories = load_memories(ROOT / "data/raw/memories.json")
    queries = load_queries(ROOT / "data/evaluation/queries.json")
    validate_query_memory_references(queries, memories)


def test_duplicate_memory_ids_are_rejected(tmp_path):
    records = json.loads((ROOT / "data/raw/memories.json").read_text(encoding="utf-8"))
    records.append(records[0])
    path = tmp_path / "duplicate_memories.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    with pytest.raises(ValueError, match="memory_id values must be unique"):
        load_memories(path)


def test_timezone_naive_timestamp_is_rejected():
    from src.data.memory_schema import Memory

    record = {
        "memory_id": "M-X", "user_id": "U-X", "content": "likes tea",
        "category": "preference", "language": "en", "session_id": "S-X",
        "timestamp": "2026-01-01T10:00:00",
    }
    with pytest.raises(ValueError, match="timezone offset"):
        Memory.from_dict(record)


def test_unknown_ground_truth_memory_id_is_rejected():
    memories = load_memories(ROOT / "data/raw/memories.json")
    query = {
        "query_id": "Q-X", "user_id": "U001", "query": "coffee?",
        "language": "en", "script": "latin", "session_id": "S-X",
        "query_timestamp": "2026-01-06T10:00:00+00:00",
        "query_type": "cross_language",
        "relevant_memory_ids": ["M-NOT-FOUND"],
    }
    with pytest.raises(ValueError, match="unknown memory ID"):
        validate_query_memory_references([query], memories)


def test_cross_user_relevance_label_is_rejected():
    memories = load_memories(ROOT / "data/raw/memories.json")
    query = {
        "query_id": "Q-X", "user_id": "U999", "query": "coffee?",
        "language": "en", "script": "latin", "session_id": "S-X",
        "query_timestamp": "2026-01-06T10:00:00+00:00",
        "query_type": "cross_language", "relevant_memory_ids": ["M001"],
    }
    with pytest.raises(ValueError, match="another user"):
        validate_query_memory_references([query], memories)


def test_same_session_relevance_label_is_rejected():
    memories = load_memories(ROOT / "data/raw/memories.json")
    query = {
        "query_id": "Q-X", "user_id": "U001", "query": "coffee?",
        "language": "en", "script": "latin", "session_id": "S001",
        "query_timestamp": "2026-01-06T10:00:00+00:00",
        "query_type": "cross_language", "relevant_memory_ids": ["M001"],
    }
    with pytest.raises(ValueError, match="earlier, different session"):
        validate_query_memory_references([query], memories)


def test_memory_after_query_is_rejected():
    memories = load_memories(ROOT / "data/raw/memories.json")
    query = {
        "query_id": "Q-X", "user_id": "U001", "query": "coffee?",
        "language": "en", "script": "latin", "session_id": "S009",
        "query_timestamp": "2025-12-31T10:00:00+00:00",
        "query_type": "cross_language", "relevant_memory_ids": ["M001"],
    }
    with pytest.raises(ValueError, match="not earlier than the query"):
        validate_query_memory_references([query], memories)
