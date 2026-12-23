from sentence_transformers import SentenceTransformer


class SentenceEmbeddingModel:
    """Thin adapter around a Sentence Transformers multilingual model.

    The default E5 model expects task prefixes: 'query: ' and 'passage: '.
    Keep those prefixes in one place so training/evaluation use consistent
    formatting.
    """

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

        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors

    def encode_queries(self, queries: list[str]):
        """Encode search queries using the E5 query instruction."""
        return self._encode([f"query: {query}" for query in queries])

    def encode_passages(self, passages: list[str]):
        """Encode stored memories as E5 passages."""
        return self._encode([f"passage: {passage}" for passage in passages])
