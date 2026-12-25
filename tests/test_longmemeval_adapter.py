import pytest

from src.data.longmemeval_adapter import convert_records


def sample_record():
    return {
        "question_id": "q1",
        "question_type": "multi-session",
        "question": "What drink does the user prefer?",
        "answer": "Coffee",
        "question_date": "2024-04-10T10:00:00",
        "haystack_session_ids": ["s1", "s2"],
        "haystack_dates": ["2024-04-01T09:00:00", "2024-04-05T09:00:00"],
        "haystack_sessions": [
            [{"role": "user", "content": "I like coffee."}],
            [{"role": "assistant", "content": "You mentioned coffee."}],
        ],
        "answer_session_ids": ["s1"],
    }


def test_converts_sessions_and_evidence_to_existing_schema():
    memories, queries = convert_records([sample_record()])
    assert len(memories) == 2
    assert memories[0]["memory_id"] == "q1::s1"
    assert memories[0]["user_id"] == "lme:q1"
    assert memories[0]["content"] == "user: I like coffee."
    assert queries[0]["relevant_memory_ids"] == ["q1::s1"]
    assert queries[0]["session_id"] == "query:q1"
    assert queries[0]["query_timestamp"].endswith("+00:00")
    assert queries[0]["is_abstention"] is False


def test_marks_abstention_and_preserves_empty_gold_set():
    record = sample_record()
    record["question_id"] = "q2_abs"
    record["answer_session_ids"] = []
    memories, queries = convert_records([record])
    assert len(memories) == 2
    assert queries[0]["query_type"] == "abstention"
    assert queries[0]["is_abstention"] is True
    assert queries[0]["relevant_memory_ids"] == []


def test_rejects_misaligned_session_arrays():
    record = sample_record()
    record["haystack_dates"] = ["2024-04-01T09:00:00"]
    with pytest.raises(ValueError, match="misaligned"):
        convert_records([record])


def test_rejects_missing_evidence_session():
    record = sample_record()
    record["answer_session_ids"] = ["missing"]
    with pytest.raises(ValueError, match="missing or empty"):
        convert_records([record])


def test_rejects_duplicate_question_ids():
    with pytest.raises(ValueError, match="Duplicate question_id"):
        convert_records([sample_record(), sample_record()])


def test_duplicate_session_ids_get_distinct_ids_and_gold_uses_has_answer():
    record = sample_record()
    record["haystack_session_ids"] = ["s1", "s1", "s2"]
    record["haystack_dates"] = [
        "2024-04-01T09:00:00",
        "2024-04-03T09:00:00",
        "2024-04-05T09:00:00",
    ]
    record["haystack_sessions"] = [
        [{"role": "user", "content": "I like coffee.", "has_answer": True}],
        [{"role": "user", "content": "I like coffee."}],
        [{"role": "assistant", "content": "You mentioned coffee."}],
    ]

    memories, queries = convert_records([record])

    assert [m["memory_id"] for m in memories] == [
        "q1::s1", "q1::s1~2", "q1::s2"
    ]
    assert queries[0]["relevant_memory_ids"] == ["q1::s1"]


def test_ambiguous_duplicate_evidence_without_has_answer_marker_is_rejected():
    record = sample_record()
    record["haystack_session_ids"] = ["s1", "s1"]
    record["haystack_dates"] = [
        "2024-04-01T09:00:00",
        "2024-04-03T09:00:00",
    ]
    record["haystack_sessions"] = [
        [{"role": "user", "content": "I like coffee."}],
        [{"role": "user", "content": "I like coffee."}],
    ]
    with pytest.raises(ValueError, match="ambiguous duplicate evidence"):
        convert_records([record])


def test_retrieval_cutoff_includes_full_haystack_and_preserves_question_date():
    record = sample_record()
    record["question_date"] = "2024-04-02T10:00:00"
    memories, queries = convert_records([record])

    latest_memory_timestamp = max(memory["timestamp"] for memory in memories)
    assert queries[0]["benchmark_question_date"] == "2024-04-02T10:00:00+00:00"
    assert queries[0]["query_timestamp"] > latest_memory_timestamp
    assert queries[0]["retrieval_cutoff_policy"] == "latest_haystack_timestamp_plus_1us"
