from sentence_transformers import SentenceTransformer


class SentenceEmbeddingModel:
    """Adapter for multilingual E5 query and passage embeddings."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        device: str | None = None,
    ):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)

    def _encode(self, texts: list[str]):
        if not texts:
            raise ValueError("texts must contain at least one item")
        return self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def encode_queries(self, queries: list[str]):
        return self._encode([f"query: {query}" for query in queries])

    def encode_passages(self, passages: list[str]):
        return self._encode([f"passage: {passage}" for passage in passages])
