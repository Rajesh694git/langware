from datetime import datetime, timezone

import numpy as np
import pytest

from src.data.memory_schema import Memory
from src.retrieval.semantic_retriever import SemanticRetriever


class FakeEmbeddingModel:
    """Deterministic vectors: no network or model download required."""

    def __init__(self):
        self.passages = None
        self.queries = None

    def encode_passages(self, texts):
        self.passages = texts
        base = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.8, 0.2]])
        return base[:len(texts)]

    def encode_queries(self, texts):
        self.queries = texts
        return np.asarray([[1.0, 0.0] for _ in texts])


def make_memory(memory_id, user_id, content, timestamp=None):
    return Memory(
        memory_id=memory_id,
        user_id=user_id,
        content=content,
        category="preference",
        language="english",
        session_id="S1",
        timestamp=timestamp or datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


def test_semantic_retriever_ranks_by_cosine_similarity():
    memories = [
        make_memory("M1", "U1", "likes tea"),
        make_memory("M2", "U1", "likes travel"),
        make_memory("M3", "U1", "likes coffee"),
    ]
    model = FakeEmbeddingModel()
    retriever = SemanticRetriever(memories, embedding_model=model)
    results = retriever.retrieve("coffee preference", "U1", top_k=3)

    assert [item[0] for item in results] == ["M1", "M3", "M2"]
    assert results[0][1] == pytest.approx(1.0)
    assert model.passages == ["likes tea", "likes travel", "likes coffee"]
    assert model.queries == ["coffee preference"]


def test_semantic_retriever_enforces_user_isolation():
    memories = [
        make_memory("M1", "U1", "likes tea"),
        make_memory("M2", "U2", "likes coffee"),
        make_memory("M3", "U1", "likes travel"),
    ]
    retriever = SemanticRetriever(memories, embedding_model=FakeEmbeddingModel())
    results = retriever.retrieve("coffee", "U1", top_k=5)
    assert {item[0] for item in results} == {"M1", "M3"}


def test_semantic_retriever_rejects_invalid_top_k():
    retriever = SemanticRetriever(
        [make_memory("M1", "U1", "likes tea")],
        embedding_model=FakeEmbeddingModel(),
    )
    with pytest.raises(ValueError, match="top_k must be positive"):
        retriever.retrieve("tea", "U1", top_k=0)


def test_semantic_retriever_rejects_empty_memories():
    with pytest.raises(ValueError, match="at least one memory"):
        SemanticRetriever([], embedding_model=FakeEmbeddingModel())


def test_semantic_retriever_excludes_memories_at_or_after_query_time():
    query_time = datetime(2026, 1, 10, tzinfo=timezone.utc)
    memories = [
        make_memory("OLD", "U1", "old preference", datetime(2026, 1, 1, tzinfo=timezone.utc)),
        make_memory("FUTURE", "U1", "future preference", datetime(2026, 1, 11, tzinfo=timezone.utc)),
        make_memory("SAME", "U1", "same time preference", query_time),
    ]
    retriever = SemanticRetriever(memories, embedding_model=FakeEmbeddingModel())
    results = retriever.retrieve("preference", "U1", top_k=5, before_timestamp=query_time)
    assert [item[0] for item in results] == ["OLD"]


def test_semantic_retriever_rejects_naive_query_cutoff():
    retriever = SemanticRetriever(
        [make_memory("M1", "U1", "likes tea")],
        embedding_model=FakeEmbeddingModel(),
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        retriever.retrieve("tea", "U1", before_timestamp=datetime(2026, 1, 2))
