from datetime import datetime, timezone

import numpy as np

from src.data.memory_schema import Memory
from src.retrieval.language_aware_retriever import LanguageAwareSemanticRetriever


class FakeEmbeddingModel:
    def __init__(self):
        self.passages = []
        self.queries = []

    def encode_passages(self, texts):
        self.passages = texts
        return np.asarray([[1.0, 0.0], [0.0, 1.0]])

    def encode_queries(self, texts):
        self.queries = texts
        return np.asarray([[1.0, 0.0]])


def make_memory(memory_id, content, language, script, timestamp):
    return Memory(
        memory_id=memory_id, user_id="u1", content=content,
        category="preference", language=language, session_id="s1",
        timestamp=datetime.fromisoformat(timestamp), script=script,
    )


def test_language_aware_retriever_prefixes_language_and_script():
    memories = [
        make_memory("m1", "Enakku Chennai-la work panna pudikkum.", "ta-latn", "latin",
                    "2026-01-01T10:00:00+00:00"),
        make_memory("m2", "I prefer vegetarian food.", "en", "latin",
                    "2026-01-01T10:00:00+00:00"),
    ]
    model = FakeEmbeddingModel()
    retriever = LanguageAwareSemanticRetriever(memories, embedding_model=model)

    assert "language: ta-latn; script: latin;" in model.passages[0]
    assert "language: en; script: latin;" in model.passages[1]
    results = retriever.retrieve(
        "Which city do I prefer?", "u1", top_k=2,
        query_language="en", query_script="latin",
    )
    assert "language: en; script: latin;" in model.queries[0]
    assert [memory_id for memory_id, _ in results] == ["m1", "m2"]


def test_language_aware_retriever_respects_user_and_time_filters():
    memories = [
        make_memory("m1", "Tamil memory", "ta", "tamil",
                    "2026-01-01T10:00:00+00:00"),
        make_memory("m2", "Later memory", "en", "latin",
                    "2026-01-03T10:00:00+00:00"),
    ]
    model = FakeEmbeddingModel()
    retriever = LanguageAwareSemanticRetriever(memories, embedding_model=model)
    results = retriever.retrieve(
        "query", "u1", top_k=5,
        before_timestamp=datetime(2026, 1, 2, tzinfo=timezone.utc),
    )
    assert [memory_id for memory_id, _ in results] == ["m1"]
