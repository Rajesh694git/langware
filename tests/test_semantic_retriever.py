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


def make_memory(memory_id, user_id, content):
    return Memory(
        memory_id=memory_id,
        user_id=user_id,
        content=content,
        category="preference",
        language="english",
        session_id="S1",
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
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
