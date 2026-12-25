from datetime import datetime

from src.data.memory_schema import Memory
from src.embeddings.embedding_model import SentenceEmbeddingModel


class LanguageAwareSemanticRetriever:
    """Exploratory E5 retriever conditioned on stored language and script metadata.

    This is a metadata-prefix ablation, not a transliteration or translation
    system. It must be evaluated against the same multilingual E5 model without
    metadata before any benefit is claimed.
    """

    def __init__(
        self,
        memories: list[Memory],
        model_name: str = "intfloat/multilingual-e5-small",
        embedding_model: SentenceEmbeddingModel | None = None,
    ):
        if not memories:
            raise ValueError("LanguageAwareSemanticRetriever requires at least one memory")
        self.memories = memories
        self.embedding_model = embedding_model or SentenceEmbeddingModel(model_name)
        passages = [
            f"language: {memory.language}; script: {memory.script or 'unknown'}; "
            f"content: {memory.content}"
            for memory in memories
        ]
        self.memory_vectors = self.embedding_model.encode_passages(passages)
        if len(self.memory_vectors) != len(self.memories):
            raise ValueError("Embedding count must match memory count")

    def retrieve(
        self,
        query: str,
        user_id: str,
        top_k: int = 5,
        before_timestamp: datetime | None = None,
        query_language: str = "unknown",
        query_script: str = "unknown",
    ) -> list[tuple[str, float]]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if before_timestamp is not None and (
            before_timestamp.tzinfo is None or before_timestamp.utcoffset() is None
        ):
            raise ValueError("before_timestamp must be timezone-aware")

        conditioned_query = (
            f"language: {query_language}; script: {query_script}; content: {query}"
        )
        query_vector = self.embedding_model.encode_queries([conditioned_query])[0]
        scores = self.memory_vectors @ query_vector
        candidates = [
            (memory.memory_id, float(score))
            for memory, score in zip(self.memories, scores)
            if memory.user_id == user_id
            and (before_timestamp is None or memory.timestamp < before_timestamp)
        ]
        return sorted(candidates, key=lambda item: item[1], reverse=True)[:top_k]
