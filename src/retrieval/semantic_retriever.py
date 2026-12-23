import numpy as np

from src.data.memory_schema import Memory
from src.embeddings.embedding_model import SentenceEmbeddingModel


class SemanticRetriever:
    def __init__(self, memories: list[Memory], model_name: str):
        self.memories = memories
        self.embedding_model = SentenceEmbeddingModel(model_name)
        self.memory_vectors = self.embedding_model.encode(
            [memory.content for memory in memories]
        )

    def retrieve(self, query: str, user_id: str, top_k: int = 5) -> list[tuple[str, float]]:
        query_vector = self.embedding_model.encode([query])[0]
        scores = self.memory_vectors @ query_vector
        candidates = [
            (memory.memory_id, float(score))
            for memory, score in zip(self.memories, scores)
            if memory.user_id == user_id
        ]
        return sorted(candidates, key=lambda item: item[1], reverse=True)[:top_k]
