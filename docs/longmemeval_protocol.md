# LongMemEval-S integration and experiment protocol

## Dataset source
Use the official LongMemEval release from the authors' Hugging Face dataset:
https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
Official repository and field documentation:
https://github.com/xiaowu0162/LongMemEval

Download the cleaned LongMemEval-S file (500 questions) to a local, untracked location. Do not commit the raw benchmark JSON to this repository. Preserve the original source file and record its SHA-256, download date, and exact variant in the experiment manifest.

## Adapter
Run:
```bash
python -m src.data.longmemeval_adapter --input /path/to/longmemeval_s_cleaned.json --output-dir data/processed/longmemeval_s
```
The adapter maps each conversation-session occurrence to one retrievable memory and maps `answer_session_ids` to relevant memory IDs. The released S split contains a small number of repeated session IDs (reported by other benchmark implementations as repeated sessions with the same turns and a later timestamp). The adapter preserves every occurrence under a deterministic unique ID (for example, `question_id::session_id~2`) rather than silently dropping one.

When a session ID is repeated, the adapter uses the turn-level `has_answer: true` marker to identify the evidence-bearing occurrence. If the repeated evidence ID cannot be disambiguated by that marker, conversion fails explicitly rather than assigning a potentially incorrect relevance label. Unique evidence IDs without a duplicate continue to map directly. The adapter preserves question type, expected answer, source-dataset label, session timestamps and original session text.

## Important construct-validity limitation
LongMemEval is an English long-term conversational-memory benchmark. The adapted experiment is a **session-level evidence retrieval** experiment. It does not by itself test Tamil-English code-mixing, transliteration, language-aware retrieval, user-specific fact extraction, or personalization accuracy. The benchmark provides a separate history per question; therefore the adapter uses one isolated pseudo-user per question ID to prevent unrelated histories from being mixed. These pseudo-users must not be interpreted as persistent real participants.

The adapter normalizes timezone-naive benchmark timestamps to UTC only to support deterministic chronological comparisons. This is a technical normalization, not a claim about the original conversation timezone. The original `question_date` is retained separately as benchmark temporal metadata. It is not used as the retrieval availability cutoff because the authors' data-generation code can assign haystack timestamps independently of the fixed question date for some task types. For this benchmark adapter, `query_timestamp` is set to one microsecond after the latest timestamp in that question's supplied haystack, so every provided session is eligible while the retriever's strict temporal filter remains enabled. This is an explicit benchmark-specific policy, not a change to the Tamil-English dataset's intended chronological query cutoff. See the authors' timestamp-generation code: https://github.com/xiaowu0162/LongMemEval/blob/main/data/custom_history/sample_haystack_and_timestamp.py.

## Baseline evaluation
After preparing the files, run the baseline runner with the generated paths. Compare keyword retrieval and multilingual E5 retrieval using the same session-level evidence labels. Report Recall@K and Precision@K, plus F1 only as a derived summary. Report results by question type as well as overall. Record K, model identifier/revision, preprocessing, package versions, run date, hardware and any failed/skipped items.

The current runner uses the original synthetic smoke-test paths by default. Supply explicit LongMemEval paths using the new CLI options:
```bash
python -m src.experiments.run_baselines --memories data/processed/longmemeval_s/memories.json --queries data/processed/longmemeval_s/queries.json --top-k 5 --output outputs/longmemeval_s_baselines.json
```

## Tamil-English research track
Do not translate LongMemEval questions and present them as naturally occurring Tanglish data. A later derived track may create controlled English-to-Tanglish and English-to-Tamil-script query variants, preserving the gold evidence sessions. Mark these as researcher-generated transformations, obtain fluent-speaker validation, and report them separately from the original English benchmark. Public Tamil-English comment datasets can inform language/script robustness analysis but are not substitutes for multi-session personal-memory histories.

## License and provenance
Check and retain the dataset's official licence and attribution from the dataset card at download time. Do not assume a third-party mirror has the same licence. Do not redistribute raw benchmark content without confirming the applicable terms.

## Reproducible download

The authors' repository documents the cleaned LongMemEval-S file at the following URL:

`https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json`

Download it with `wget` or the Hugging Face CLI, then retain the original file outside version control. Record SHA-256 and download date in the run manifest.
