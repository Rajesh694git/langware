import re
from collections import Counter
from datetime import datetime

from src.data.memory_schema import Memory


def tokenize(text: str) -> list[str]:
    # Basic lexical baseline only; Tamil morphology/transliteration handling
    # will require a separately documented preprocessing experiment.
    return re.findall(r"[\w]+", text.casefold())


class KeywordRetriever:
    def __init__(self, memories: list[Memory]):
        self.memories = memories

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
        query_terms = Counter(tokenize(query))
        scored = []
        for memory in self.memories:
            if memory.user_id != user_id:
                continue
            if before_timestamp is not None and memory.timestamp >= before_timestamp:
                continue
            memory_terms = Counter(tokenize(memory.content))
            overlap = sum((query_terms & memory_terms).values())
            scored.append((memory.memory_id, float(overlap)))
        return sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]
