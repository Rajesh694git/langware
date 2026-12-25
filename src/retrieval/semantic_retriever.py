from datetime import datetime

from src.data.memory_schema import Memory
from src.embeddings.embedding_model import SentenceEmbeddingModel


class SemanticRetriever:
    """Exact cosine-similarity retriever over precomputed memory vectors."""

    def __init__(
        self,
        memories: list[Memory],
        model_name: str = "intfloat/multilingual-e5-small",
        embedding_model: SentenceEmbeddingModel | None = None,
    ):
        if not memories:
            raise ValueError("SemanticRetriever requires at least one memory")

        self.memories = memories
        self.embedding_model = embedding_model or SentenceEmbeddingModel(model_name)
        self.memory_vectors = self.embedding_model.encode_passages(
            [memory.content for memory in memories]
        )
        if len(self.memory_vectors) != len(self.memories):
            raise ValueError("Embedding count must match memory count")

    def retrieve(
        self,
        query: str,
        user_id: str,
        top_k: int = 5,
        before_timestamp: datetime | None = None,
    ) -> list[tuple[str, float]]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if before_timestamp is not None and (
            before_timestamp.tzinfo is None or before_timestamp.utcoffset() is None
        ):
            raise ValueError("before_timestamp must be timezone-aware")

        query_vector = self.embedding_model.encode_queries([query])[0]
        scores = self.memory_vectors @ query_vector
        candidates = [
            (memory.memory_id, float(score))
            for memory, score in zip(self.memories, scores)
            if memory.user_id == user_id
            and (before_timestamp is None or memory.timestamp < before_timestamp)
        ]
        return sorted(candidates, key=lambda item: item[1], reverse=True)[:top_k]
