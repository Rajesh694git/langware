from pathlib import Path

from src.data.dataset_loader import load_memories, load_queries

ROOT = Path(__file__).resolve().parents[1]


def test_sample_memories_load():
    memories = load_memories(ROOT / "data/raw/memories.json")
    assert len(memories) == 3
    assert memories[0].memory_id == "M001"


def test_sample_queries_load():
    queries = load_queries(ROOT / "data/evaluation/queries.json")
    assert len(queries) == 2
    assert queries[0]["query_id"] == "Q001"
