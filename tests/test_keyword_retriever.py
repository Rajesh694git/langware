from datetime import datetime, timezone

import pytest

from src.data.memory_schema import Memory
from src.retrieval.keyword_retriever import KeywordRetriever


def memory(memory_id, timestamp):
    return Memory(
        memory_id=memory_id,
        user_id="U1",
        content="likes filter coffee",
        category="preference",
        language="english",
        session_id=memory_id,
        timestamp=timestamp,
    )


def test_keyword_retriever_excludes_future_and_same_time_memories():
    query_time = datetime(2026, 1, 10, tzinfo=timezone.utc)
    memories = [
        memory("OLD", datetime(2026, 1, 1, tzinfo=timezone.utc)),
        memory("FUTURE", datetime(2026, 1, 11, tzinfo=timezone.utc)),
        memory("SAME", query_time),
    ]
    results = KeywordRetriever(memories).retrieve(
        "filter coffee", "U1", top_k=5, before_timestamp=query_time
    )
    assert [item[0] for item in results] == ["OLD"]


def test_keyword_retriever_rejects_naive_query_cutoff():
    retriever = KeywordRetriever([
        memory("M1", datetime(2026, 1, 1, tzinfo=timezone.utc))
    ])
    with pytest.raises(ValueError, match="timezone-aware"):
        retriever.retrieve("coffee", "U1", before_timestamp=datetime(2026, 1, 2))
