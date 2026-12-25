from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass(frozen=True)
class Memory:
    """One normalized long-term memory with its original linguistic form."""

    memory_id: str
    user_id: str
    content: str
    category: str
    language: str
    session_id: str
    timestamp: datetime
    topic: Optional[str] = None
    source_text: Optional[str] = None
    script: Optional[str] = None

    @classmethod
    def from_dict(cls, item: dict) -> "Memory":
        if not isinstance(item, dict):
            raise TypeError("Each memory record must be a JSON object")

        required = (
            "memory_id", "user_id", "content", "category",
            "language", "session_id", "timestamp"
        )
        missing = [field for field in required if field not in item]
        if missing:
            raise ValueError(f"Missing required memory fields: {missing}")

        string_fields = (
            "memory_id", "user_id", "content", "category",
            "language", "session_id"
        )
        for field in string_fields:
            value = item[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"'{field}' must be a non-empty string")

        timestamp = item["timestamp"]
        if isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            except ValueError as error:
                raise ValueError(
                    "'timestamp' must be a valid ISO-8601 datetime"
                ) from error
        if not isinstance(timestamp, datetime):
            raise TypeError("'timestamp' must be a datetime or ISO-8601 string")
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("'timestamp' must include a timezone offset")

        optional_fields = ("topic", "source_text", "script")
        for field in optional_fields:
            value = item.get(field)
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(f"'{field}' must be a non-empty string when provided")

        return cls(
            memory_id=item["memory_id"].strip(),
            user_id=item["user_id"].strip(),
            content=item["content"].strip(),
            category=item["category"].strip().casefold(),
            language=item["language"].strip().casefold(),
            session_id=item["session_id"].strip(),
            timestamp=timestamp,
            topic=item.get("topic").strip() if item.get("topic") else None,
            source_text=(
                item.get("source_text").strip() if item.get("source_text") else None
            ),
            script=item.get("script").strip().casefold() if item.get("script") else None,
        )
