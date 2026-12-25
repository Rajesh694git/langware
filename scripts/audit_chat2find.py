"""Reproducible structural and heuristic language audit for Chat2Find JSON/JSONL.

Language labels are exploratory heuristics, not gold annotations. In particular,
Latin-script Tamil (Tanglish) is identified with a small transparent lexicon and
must be manually checked before being used as a research label.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

TAMIL_RANGE = (0x0B80, 0x0BFF)
SINHALA_RANGE = (0x0D80, 0x0DFF)
LATIN_RE = re.compile(r"[A-Za-z]")
WORD_RE = re.compile(r"[a-z]+", re.IGNORECASE)

# Deliberately conservative starter lexicon. Extend only with documented review.
TANGLISH_MARKERS = {
    "aama", "aamam", "akka", "anna", "appa", "athu", "avanga",
    "da", "dei", "di", "dhaan", "epdi", "eppadi", "enga", "enakku",
    "enna", "ennaku", "inga", "illa", "illai", "innaiku", "inniku",
    "ippo", "iruka", "irukku", "kooda", "ku", "la", "ma", "machan",
    "machi", "naan", "nalla", "nalai", "nalaiku", "nee", "neenga",
    "panna", "pannina", "pannunga", "pannuren", "panra", "poren", "pudikkum",
    "pidikkum", "romba", "sari", "sollu", "sollunga", "thaan",
    "unga", "unakku", "varen", "venam", "venum",
}
ENGLISH_MARKERS = {
    "a", "about", "an", "and", "are", "can", "do", "for", "from",
    "how", "i", "in", "is", "it", "me", "my", "of", "on", "or",
    "like", "please", "the", "to", "was", "we", "what", "when", "where",
    "with", "you", "your",
}


def _script_counts(text: str) -> dict[str, int]:
    counts = {"tamil": 0, "sinhala": 0, "latin": 0, "other_letters": 0}
    for char in text:
        code = ord(char)
        if TAMIL_RANGE[0] <= code <= TAMIL_RANGE[1]:
            counts["tamil"] += 1
        elif SINHALA_RANGE[0] <= code <= SINHALA_RANGE[1]:
            counts["sinhala"] += 1
        elif LATIN_RE.fullmatch(char):
            counts["latin"] += 1
        elif char.isalpha():
            counts["other_letters"] += 1
    return counts


def classify_text(text: str) -> tuple[str, dict[str, int]]:
    """Return an observable-script label plus cautious Latin-script heuristic."""
    counts = _script_counts(text)
    has_ta = counts["tamil"] > 0
    has_si = counts["sinhala"] > 0
    has_latin = counts["latin"] > 0
    words = {word.lower() for word in WORD_RE.findall(text)}
    tamil_hits = words & TANGLISH_MARKERS
    english_hits = words & ENGLISH_MARKERS

    if has_ta and has_si:
        label = "tamil_sinhala_mixed_script"
    elif has_ta and has_latin:
        label = "tamil_latin_mixed_script"
    elif has_si and has_latin:
        label = "sinhala_latin_mixed_script"
    elif has_ta:
        label = "tamil_script"
    elif has_si:
        label = "sinhala_script"
    elif has_latin and len(tamil_hits) >= 2 and english_hits:
        label = "latin_tanglish_heuristic"
    elif has_latin and len(tamil_hits) >= 2:
        label = "romanized_tamil_candidate"
    elif has_latin:
        label = "latin_unclassified"
    else:
        label = "other_or_empty"
    return label, counts


def load_records(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        records = []
        for line_number, line in enumerate(raw.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
        return records

    payload = json.loads(raw)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("train", "data", "records"):
            if isinstance(payload.get(key), list):
                return payload[key]
    raise ValueError("Expected a JSON array or an object containing train/data/records array")


def _empty_script_counts() -> Counter:
    return Counter({"tamil": 0, "sinhala": 0, "latin": 0, "other_letters": 0})


def audit_records(records: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    role_counts: Counter = Counter()
    message_labels: Counter = Counter()
    user_message_labels: Counter = Counter()
    script_totals = _empty_script_counts()
    user_script_totals = _empty_script_counts()
    message_lengths: list[int] = []
    user_turn_counts: Counter = Counter()
    assistant_turn_counts: Counter = Counter()
    record_labels: Counter = Counter()
    manual_candidates: dict[str, list[dict[str, Any]]] = {}
    invalid_records = 0
    records_without_messages = 0
    malformed_messages = 0
    non_string_content = 0
    empty_content = 0
    tool_call_messages = 0
    tool_role_messages = 0
    message_total = 0
    total_chars = 0
    user_message_total = 0
    duplicate_record_signatures = Counter()

    for record_index, record in enumerate(records):
        if not isinstance(record, dict):
            invalid_records += 1
            continue
        messages = record.get("messages")
        if not isinstance(messages, list):
            records_without_messages += 1
            continue

        signature = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        duplicate_record_signatures[signature] += 1
        user_texts: list[str] = []
        all_texts: list[str] = []
        user_count = 0
        assistant_count = 0

        for message_index, message in enumerate(messages):
            if not isinstance(message, dict):
                malformed_messages += 1
                continue
            role = str(message.get("role", "missing")).strip().lower() or "missing"
            role_counts[role] += 1
            message_total += 1
            if role == "tool":
                tool_role_messages += 1
            if role == "assistant" and (message.get("tool_calls") or message.get("function_call")):
                tool_call_messages += 1

            content = message.get("content")
            if content is None:
                content = ""
            if not isinstance(content, str):
                non_string_content += 1
                continue
            if not content.strip():
                empty_content += 1
                continue

            text = content.strip()
            all_texts.append(text)
            total_chars += len(text)
            label, counts = classify_text(text)
            message_labels[label] += 1
            for key, value in counts.items():
                script_totals[key] += value

            if role == "user":
                user_count += 1
                user_message_total += 1
                user_texts.append(text)
                user_message_labels[label] += 1
                for key, value in counts.items():
                    user_script_totals[key] += value
                manual_candidates.setdefault(label, []).append({
                    "record_index": record_index,
                    "message_index": message_index,
                    "role": role,
                    "heuristic_label": label,
                    "content": text[:1200],
                })
            elif role == "assistant":
                assistant_count += 1

        user_turn_counts[user_count] += 1
        assistant_turn_counts[assistant_count] += 1
        if user_count >= 2:
            record_labels["two_or_more_user_turns"] += 1
        else:
            record_labels["zero_or_one_user_turn"] += 1
        if len(messages) > 3:
            record_labels["more_than_three_messages"] += 1
        else:
            record_labels["three_or_fewer_messages"] += 1
        message_lengths.append(len(messages))
        # Record-level language label is based on user messages only.
        combined_user = "\n".join(user_texts)
        record_label, _ = classify_text(combined_user)
        record_labels[f"user_content:{record_label}"] += 1

    duplicate_records = sum(count - 1 for count in duplicate_record_signatures.values() if count > 1)
    report = {
        "dataset": "Chat2Find/Chat2Find-Instruct-Reasoning-Sample",
        "records_total": len(records),
        "records_with_messages": len(records) - records_without_messages - invalid_records,
        "invalid_non_object_records": invalid_records,
        "records_without_messages_array": records_without_messages,
        "duplicate_message_payload_records_beyond_first": duplicate_records,
        "messages_total_valid_objects": message_total,
        "messages_with_non_string_content": non_string_content,
        "messages_with_empty_content": empty_content,
        "malformed_message_entries": malformed_messages,
        "message_role_counts": dict(sorted(role_counts.items())),
        "message_language_heuristics_all_roles": dict(sorted(message_labels.items())),
        "message_language_heuristics_user_only": dict(sorted(user_message_labels.items())),
        "script_character_counts_all_roles": dict(script_totals),
        "script_character_counts_user_only": dict(user_script_totals),
        "user_messages_total_nonempty": user_message_total,
        "mean_messages_per_record": round(sum(message_lengths) / len(message_lengths), 3) if message_lengths else 0,
        "min_messages_per_record": min(message_lengths) if message_lengths else 0,
        "max_messages_per_record": max(message_lengths) if message_lengths else 0,
        "records_by_user_turn_count": {str(k): v for k, v in sorted(user_turn_counts.items())},
        "records_with_two_or_more_user_turns": record_labels["two_or_more_user_turns"],
        "records_with_zero_or_one_user_turn": record_labels["zero_or_one_user_turn"],
        "records_with_more_than_three_messages": record_labels["more_than_three_messages"],
        "records_with_three_or_fewer_messages": record_labels["three_or_fewer_messages"],
        "user_content_record_language_heuristics": dict(sorted(
            (key.removeprefix("user_content:"), value)
            for key, value in record_labels.items() if key.startswith("user_content:")
        )),
        "assistant_messages_with_tool_call_fields": tool_call_messages,
        "tool_role_messages": tool_role_messages,
        "total_nonempty_content_characters": total_chars,
        "classification_warning": (
            "Tamil/Sinhala script counts are Unicode-range observations. "
            "Latin Tanglish labels are lexicon heuristics, not validated language identification. "
            "Manually inspect the stratified review sample before reporting language percentages."
        ),
    }
    return report, manual_candidates


def build_manual_sample(
    candidates: dict[str, list[dict[str, Any]]], per_label: int, seed: int
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    sample: list[dict[str, Any]] = []
    for label in sorted(candidates):
        items = list(candidates[label])
        rng.shuffle(items)
        sample.extend(items[:per_label])
    return sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Chat2Find public sample JSON/JSONL.")
    parser.add_argument("--input", required=True, type=Path, help="Local JSON or JSONL dataset file")
    parser.add_argument("--output", type=Path, default=Path("outputs/chat2find_audit.json"))
    parser.add_argument(
        "--manual-sample-output", type=Path,
        default=Path("outputs/chat2find_manual_review_sample.jsonl"),
    )
    parser.add_argument("--per-label-sample", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if args.per_label_sample < 0:
        raise ValueError("--per-label-sample cannot be negative")

    records = load_records(args.input)
    report, candidates = audit_records(records)
    report["input_file"] = args.input.name
    report["input_file_bytes"] = args.input.stat().st_size
    report["input_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    report["manual_review_sample_seed"] = args.seed
    report["manual_review_sample_per_heuristic_label"] = args.per_label_sample

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sample = build_manual_sample(candidates, args.per_label_sample, args.seed)
    args.manual_sample_output.parent.mkdir(parents=True, exist_ok=True)
    with args.manual_sample_output.open("w", encoding="utf-8") as handle:
        for row in sample:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({
        "records": report["records_total"],
        "messages": report["messages_total_valid_objects"],
        "user_messages": report["user_messages_total_nonempty"],
        "heuristic_user_message_labels": report["message_language_heuristics_user_only"],
        "report": str(args.output),
        "manual_review_sample": str(args.manual_sample_output),
        "manual_review_rows": len(sample),
        "sha256": report["input_sha256"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
