from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass(frozen=True)
class Memory:
    memory_id: str
    user_id: str
    content: str
    category: str
    language: str
    session_id: str
    timestamp: datetime
    topic: Optional[str] = None

    @classmethod
    def from_dict(cls, item: dict) -> "Memory":
        required = (
            "memory_id", "user_id", "content", "category",
            "language", "session_id", "timestamp"
        )
        missing = [field for field in required if field not in item]
        if missing:
            raise ValueError(f"Missing required memory fields: {missing}")

        timestamp = item["timestamp"]
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))

        return cls(
            memory_id=str(item["memory_id"]),
            user_id=str(item["user_id"]),
            content=str(item["content"]),
            category=str(item["category"]),
            language=str(item["language"]),
            session_id=str(item["session_id"]),
            timestamp=timestamp,
            topic=item.get("topic"),
        )
