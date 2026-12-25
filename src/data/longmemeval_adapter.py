"""Convert the official LongMemEval-S format into Langware's retrieval schema.

Each benchmark question is treated as an isolated pseudo-user because the
benchmark supplies a separate history per question, not persistent identities
shared across questions. One conversation session becomes one retrievable
memory unit. This adapter evaluates evidence-session retrieval, not fact-level
memory extraction.
"""
import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dateutil import parser as date_parser


def parse_timestamp(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty timestamp string")
    text = value.strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        # The released benchmark also contains human-readable date strings.
        cleaned = re.sub(r"\s*\([^)]*\)", "", text)
        parsed = date_parser.parse(cleaned)
    # The benchmark timestamps do not consistently carry a timezone.
    # Treat naive values as UTC solely for deterministic chronological ordering.
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


def session_text(session: Any, question_id: str, session_id: str) -> str:
    if not isinstance(session, list):
        raise ValueError(f"{question_id}/{session_id}: session must be a list")
    lines = []
    for turn in session:
        if not isinstance(turn, dict):
            raise ValueError(f"{question_id}/{session_id}: each turn must be an object")
        role = str(turn.get("role", "unknown")).strip()
        content = turn.get("content", "")
        if not isinstance(content, str):
            raise ValueError(f"{question_id}/{session_id}: turn content must be text")
        if content.strip():
            lines.append(f"{role}: {content.strip()}")
    return "\n".join(lines).strip()


def convert_records(records: list[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
    memories: list[dict] = []
    queries: list[dict] = []
    seen_questions = set()

    for item in records:
        qid = item.get("question_id")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError("Every LongMemEval record needs a question_id")
        qid = qid.strip()
        if qid in seen_questions:
            raise ValueError(f"Duplicate question_id: {qid}")
        seen_questions.add(qid)

        sessions = item.get("haystack_sessions")
        session_ids = item.get("haystack_session_ids")
        session_dates = item.get("haystack_dates")
        evidence_ids = item.get("answer_session_ids")
        if not all(isinstance(x, list) for x in (sessions, session_ids, session_dates, evidence_ids)):
            raise ValueError(f"{qid}: sessions, ids, dates and evidence must be arrays")
        if not (len(sessions) == len(session_ids) == len(session_dates)):
            raise ValueError(f"{qid}: haystack sessions, IDs and dates are misaligned")

        # Per-question pseudo-user isolation avoids mixing separate benchmark
        # histories that do not represent one shared real-world user.
        user_id = f"lme:{qid}"
        id_map = {}
        for session, sid, date_value in zip(sessions, session_ids, session_dates):
            if not isinstance(sid, str) or not sid:
                raise ValueError(f"{qid}: session IDs must be non-empty strings")
            memory_id = f"{qid}::{sid}"
            if memory_id in id_map.values():
                raise ValueError(f"{qid}: duplicate session ID {sid}")
            content = session_text(session, qid, sid)
            if not content:
                continue
            timestamp = parse_timestamp(date_value, f"{qid}/{sid} haystack_date")
            memories.append({
                "memory_id": memory_id,
                "user_id": user_id,
                "content": content,
                "category": "conversation_session",
                "language": "en",
                "session_id": sid,
                "timestamp": timestamp,
                "topic": str(item.get("question_type", "unspecified")),
                "source_text": content,
                "script": "latin",
                "source_dataset": "LongMemEval-S",
            })
            id_map[sid] = memory_id

        unknown_evidence = [sid for sid in evidence_ids if sid not in id_map]
        if unknown_evidence:
            raise ValueError(f"{qid}: evidence sessions missing or empty: {unknown_evidence}")

        query = item.get("question")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"{qid}: question must be non-empty text")
        is_abstention = qid.endswith("_abs") or not evidence_ids
        queries.append({
            "query_id": qid,
            "user_id": user_id,
            "query": query.strip(),
            "language": "en",
            "script": "latin",
            "session_id": f"query:{qid}",
            "query_timestamp": parse_timestamp(item.get("question_date"), f"{qid} question_date"),
            "query_type": "abstention" if is_abstention else str(item.get("question_type", "unspecified")),
            "benchmark_question_type": str(item.get("question_type", "unspecified")),
            "is_abstention": is_abstention,
            "relevant_memory_ids": [id_map[sid] for sid in evidence_ids],
            "expected_answer": item.get("answer"),
            "source_dataset": "LongMemEval-S",
        })
    return memories, queries


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare LongMemEval-S for Langware.")
    parser.add_argument("--input", required=True, help="Path to official longmemeval_s_cleaned.json")
    parser.add_argument("--output-dir", default="data/processed/longmemeval_s")
    args = parser.parse_args()

    source = Path(args.input)
    if not source.is_file():
        raise FileNotFoundError(f"LongMemEval input not found: {source}")
    records = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("LongMemEval input must be a JSON array")
    memories, queries = convert_records(records)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "memories.json").write_text(
        json.dumps(memories, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "queries.json").write_text(
        json.dumps(queries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "dataset_name": "LongMemEval-S",
        "source_file": source.name,
        "questions": len(queries),
        "non_empty_sessions": len(memories),
        "retrieval_unit": "conversation session",
        "ground_truth": "answer_session_ids mapped to session-level memory IDs",
        "pseudo_user_strategy": "one isolated pseudo-user per question_id",
        "timestamp_normalization": "naive benchmark timestamps interpreted as UTC",
        "language": "English",
        "research_caveat": "This adapter evaluates evidence-session retrieval. It does not evaluate Tamil-English cross-lingual retrieval or fact extraction.",
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Prepared {len(queries)} questions and {len(memories)} session memories in {out}")


if __name__ == "__main__":
    main()
