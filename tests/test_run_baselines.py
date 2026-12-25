from datetime import datetime, timezone

from src.data.memory_schema import Memory
from src.experiments.run_baselines import evaluate_retriever


class FixedRetriever:
    def __init__(self):
        self.requested_k = None

    def retrieve(self, query, user_id, top_k=5, before_timestamp=None):
        self.requested_k = top_k
        return [("earlier", 0.9)][:top_k]


def make_memory(memory_id, user_id, timestamp):
    return Memory(
        memory_id=memory_id,
        user_id=user_id,
        content="memory content",
        category="general",
        language="en",
        session_id=memory_id,
        timestamp=datetime.fromisoformat(timestamp),
    )


def test_precision_k_uses_only_memories_available_at_query_time():
    memories = [
        make_memory("earlier", "u1", "2024-01-01T00:00:00+00:00"),
        make_memory("future", "u1", "2024-03-01T00:00:00+00:00"),
        make_memory("other-user", "u2", "2024-01-02T00:00:00+00:00"),
    ]
    query = {
        "query_id": "q1",
        "user_id": "u1",
        "query": "memory",
        "query_timestamp": "2024-02-01T00:00:00+00:00",
        "query_type": "single-session",
        "relevant_memory_ids": ["earlier"],
    }
    retriever = FixedRetriever()

    result = evaluate_retriever("fixed", retriever, [query], memories, top_k=5)

    assert retriever.requested_k == 1
    assert result["per_query"][0]["k"] == 1
    assert result["macro_precision"] == 1.0
    assert result["macro_recall"] == 1.0
