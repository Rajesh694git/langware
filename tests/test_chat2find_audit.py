import json

from scripts.audit_chat2find import audit_records, build_manual_sample, classify_text, load_records


def test_classifies_observable_tamil_and_sinhala_scripts():
    assert classify_text("வணக்கம் நண்பா")[0] == "tamil_script"
    assert classify_text("ආයුබෝවන්")[0] == "sinhala_script"


def test_tanglish_is_only_a_heuristic_candidate():
    label, _ = classify_text("Naan coffee romba like pannuren")
    assert label == "latin_tanglish_heuristic"


def test_mixed_script_is_detected():
    assert classify_text("வணக்கம் hello")[0] == "tamil_latin_mixed_script"


def test_audit_counts_roles_and_user_turns():
    records = [{
        "messages": [
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "வணக்கம்"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Naan coffee romba like pannuren"},
            {"role": "assistant", "content": "Sure"},
        ]
    }]
    report, candidates = audit_records(records)
    assert report["records_total"] == 1
    assert report["message_role_counts"]["user"] == 2
    assert report["records_with_two_or_more_user_turns"] == 1
    assert report["message_language_heuristics_user_only"]["tamil_script"] == 1
    assert report["message_language_heuristics_user_only"]["latin_tanglish_heuristic"] == 1
    assert set(candidates) >= {"tamil_script", "latin_tanglish_heuristic"}


def test_load_json_and_jsonl(tmp_path):
    rows = [{"messages": [{"role": "user", "content": "Hi"}]}]
    json_path = tmp_path / "sample.json"
    json_path.write_text(json.dumps(rows), encoding="utf-8")
    jsonl_path = tmp_path / "sample.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    assert load_records(json_path) == rows
    assert load_records(jsonl_path) == rows


def test_manual_sample_is_reproducible():
    candidates = {"a": [{"id": i} for i in range(10)]}
    assert build_manual_sample(candidates, 3, 17) == build_manual_sample(candidates, 3, 17)
