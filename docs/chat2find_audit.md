# Chat2Find Public Sample Audit

## Purpose

This audit describes the structure and observable language/script patterns in the public
5,000-record Chat2Find Instruct-Reasoning Sample. It is a supplementary language-resource audit,
not a cross-session personalized-memory benchmark.

Source: https://huggingface.co/datasets/Chat2Find/Chat2Find-Instruct-Reasoning-Sample

The dataset card describes a JSONL sample with a `messages` array and role/content fields.
The following results were produced by the reproducible GitHub Actions audit on 2026-12-25.
The exact input SHA-256 was
`0dd56f52dc1e8578b06206460fe0a96676b42520988223f1d86eb513a3cff855`.

## Automated audit results

| Measure | Result |
|---|---:|
| Records | 5,000 |
| Records with a messages array | 5,000 |
| Valid message objects | 21,883 |
| Non-empty user messages | 6,501 |
| Mean messages per record | 4.377 |
| Minimum / maximum messages per record | 3 / 15 |
| Records with 2 or more user messages | 1,499 (29.98%) |
| Records with 1 user message | 3,501 (70.02%) |
| Records with more than 3 messages | 2,682 |
| Assistant messages with tool-call fields | 1,632 |
| Tool-role messages | 2,034 |
| Empty message contents | 1,669 |
| Non-string message contents | 1 |

### User-message script and language heuristics

| Heuristic label | User messages |
|---|---:|
| Tamil script | 1,685 |
| Tamil + Latin mixed script | 1,072 |
| Sinhala script | 1,183 |
| Sinhala + Latin mixed script | 857 |
| Latin Tanglish heuristic | 36 |
| Romanized Tamil candidate | 9 |
| Latin unclassified | 1,658 |
| Tamil + Sinhala mixed script | 1 |

These are message-level heuristic counts and are not mutually equivalent to gold language labels.
Tamil/Sinhala labels observe Unicode script ranges. Tamil + Latin mixed-script messages may
contain English, transliteration, names, or code tokens; the script-only rule does not prove
that every such message is Tamil-English code-mixing. The Tanglish lexicon is deliberately
small and conservative, so 36 is a lower-coverage heuristic count, not the dataset's true
Tanglish prevalence.

At record level, after combining each record's user messages, the corresponding heuristic
counts were: Tamil script 1,126; Tamil + Latin mixed script 967; Sinhala script 852;
Sinhala + Latin mixed script 772; Latin unclassified 1,236; Tanglish heuristic 38;
romanized Tamil candidate 8; Tamil + Sinhala mixed script 1.

The publisher's approximate 70/30 single-/multi-turn split is consistent with the audit's
user-message count: 3,501 records have one user message and 1,499 have at least two. This is a
structural comparison, not independent validation of the publisher's language labels.

## Download

Install the Hugging Face CLI if it is not already available:

```bash
python -m pip install -U huggingface_hub
hf download Chat2Find/Chat2Find-Instruct-Reasoning-Sample reasoning_instruct_sample_5k.jsonl \
  --repo-type dataset --local-dir data/external/chat2find
```

If the repository file name changes, inspect the dataset's Files tab and pass the downloaded
JSON/JSONL path to the audit script. Do not commit the raw dataset to Git.

## Run

```bash
python -m scripts.audit_chat2find \
  --input data/external/chat2find/reasoning_instruct_sample_5k.jsonl \
  --output outputs/chat2find_audit.json \
  --manual-sample-output outputs/chat2find_manual_review_sample.jsonl \
  --per-label-sample 8 --seed 42
```

The report records the input SHA-256, record/message counts, role counts, user-turn counts,
message-length distribution, tool-call indicators, Unicode script counts, and language
heuristics. The manual-review file contains a deterministic sample of user messages grouped
by heuristic label. Keep both generated outputs local; do not commit source text excerpts.

The GitHub Actions audit publishes only the aggregate JSON report as a short-lived artifact;
the raw dataset and manual-review excerpts are not uploaded.

## Classification policy and limitations

- Tamil and Sinhala script labels are based on Unicode block counts.
- Latin-script text is not automatically labelled English.
- A small explicit transliteration lexicon produces `latin_tanglish_heuristic` or
  `romanized_tamil_candidate` candidates.
- These labels are not gold language annotations. Lexicon coverage is incomplete, and names,
  borrowed words, short utterances and other languages can cause false positives/negatives.
- A record's message count is not the same as conversational turn count. The report separately
  counts user messages; two or more user messages are treated as a conservative multi-user-turn
  indicator.
- Tool-call fields and tool-role messages are counted structurally; no claim is made that all
  such records are natural user-assistant conversations.
- The 57-item stratified manual-review sample was generated deterministically but has not yet
  been manually annotated. Do not report heuristic Tanglish percentages as validated dataset
  composition. Review the sample and revise the lexicon only with documented annotation decisions.

## Research-use decision

The sample can support exploratory analysis of Tamil/Sinhala/English message content and
within-record multi-turn structure. Its published schema does not provide persistent user IDs,
conversation-session IDs or timestamps. Therefore, it cannot directly support user-level splits,
chronological cross-session memory retrieval, or temporal leakage checks.

Do not fabricate user identities, sessions, timestamps or relevance labels. Do not treat this
sample as the thesis's primary long-term-memory benchmark. It may be useful as a supplementary
source for language-aware representation experiments, subject to a separate review of sample
quality and licensing.
