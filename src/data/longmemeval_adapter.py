"""Convert the official LongMemEval-S format into Langware's retrieval schema.

Each benchmark question is treated as an isolated pseudo-user because the
benchmark supplies a separate history per question, not persistent identities
shared across questions. One conversation-session occurrence becomes one
retrievable memory unit. Repeated session IDs are retained as distinct
occurrences with deterministic suffixes; answer-bearing occurrences are
disambiguated using the benchmark's turn-level has_answer marker.
"""
import argparse
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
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
        occurrence_counts: dict[str, int] = defaultdict(int)
        occurrences_by_session_id: dict[str, list[tuple[str, bool]]] = defaultdict(list)
        session_timestamps: list[str] = []

        for session, sid, date_value in zip(sessions, session_ids, session_dates):
            if not isinstance(sid, str) or not sid:
                raise ValueError(f"{qid}: session IDs must be non-empty strings")
            occurrence_counts[sid] += 1
            occurrence = occurrence_counts[sid]
            memory_id = f"{qid}::{sid}" if occurrence == 1 else f"{qid}::{sid}~{occurrence}"

            if not isinstance(session, list):
                raise ValueError(f"{qid}/{sid}: session must be a list")
            has_answer = any(
                isinstance(turn, dict) and turn.get("has_answer") is True
                for turn in session
            )
            content = session_text(session, qid, sid)
            if not content:
                continue
            timestamp = parse_timestamp(date_value, f"{qid}/{sid} haystack_date")
            session_timestamps.append(timestamp)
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
            occurrences_by_session_id[sid].append((memory_id, has_answer))

        # Use answer_session_ids as the session-level gold set. When a session
        # ID occurs more than once, has_answer identifies the exact occurrence.
        # If the repeated ID has no unique turn-level marker, fail loudly rather
        # than silently assigning ambiguous relevance labels.
        relevant_memory_ids = []
        for sid in evidence_ids:
            if not isinstance(sid, str) or not sid:
                raise ValueError(f"{qid}: evidence session IDs must be non-empty strings")
            occurrences = occurrences_by_session_id.get(sid, [])
            if not occurrences:
                raise ValueError(f"{qid}: evidence session missing or empty: {sid}")
            marked = [memory_id for memory_id, has_answer in occurrences if has_answer]
            if marked:
                relevant_memory_ids.extend(marked)
            elif len(occurrences) == 1:
                relevant_memory_ids.append(occurrences[0][0])
            else:
                raise ValueError(
                    f"{qid}: ambiguous duplicate evidence session ID {sid}; "
                    "no unique has_answer occurrence is marked"
                )

        query = item.get("question")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"{qid}: question must be non-empty text")
        benchmark_question_date = parse_timestamp(item.get("question_date"), f"{qid} question_date")
        # LongMemEval question_date is temporal-reasoning metadata, not a strict
        # history-availability boundary: the authors' generator can assign
        # haystack timestamps independently on the same day. The full haystack
        # is the retrieval corpus, so define the retrieval cutoff immediately
        # after its latest timestamp and preserve question_date separately.
        if session_timestamps:
            latest_session_timestamp = max(datetime.fromisoformat(value) for value in session_timestamps)
            retrieval_timestamp = (latest_session_timestamp + timedelta(microseconds=1)).isoformat()
        else:
            retrieval_timestamp = benchmark_question_date
        is_abstention = qid.endswith("_abs") or not evidence_ids
        queries.append({
            "query_id": qid,
            "user_id": user_id,
            "query": query.strip(),
            "language": "en",
            "script": "latin",
            "session_id": f"query:{qid}",
            "query_timestamp": retrieval_timestamp,
            "benchmark_question_date": benchmark_question_date,
            "retrieval_cutoff_policy": "latest_haystack_timestamp_plus_1us",
            "query_type": "abstention" if is_abstention else str(item.get("question_type", "unspecified")),
            "benchmark_question_type": str(item.get("question_type", "unspecified")),
            "is_abstention": is_abstention,
            "relevant_memory_ids": sorted(set(relevant_memory_ids)),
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
        "retrieval_unit": "conversation session occurrence",
        "ground_truth": "answer_session_ids mapped to occurrence IDs; has_answer disambiguates duplicate IDs",
        "pseudo_user_strategy": "one isolated pseudo-user per question_id",
        "timestamp_normalization": "naive benchmark timestamps interpreted as UTC",
        "retrieval_cutoff_policy": "query_timestamp is latest haystack timestamp plus one microsecond; original question_date is preserved separately because it is not a strict availability cutoff in the benchmark generator",
        "language": "English",
        "research_caveat": "This adapter evaluates evidence-session retrieval. It does not evaluate Tamil-English cross-lingual retrieval or fact extraction.",
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Prepared {len(queries)} questions and {len(memories)} session memories in {out}")


if __name__ == "__main__":
    main()
