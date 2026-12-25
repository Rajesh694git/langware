# Chat2Find Public Sample Audit

## Purpose

This audit describes the structure and observable language/script patterns in the public
5,000-row Chat2Find Instruct-Reasoning Sample. It is a supplementary language-resource audit,
not a cross-session personalized-memory benchmark.

Source: https://huggingface.co/datasets/Chat2Find/Chat2Find-Instruct-Reasoning-Sample

The dataset card describes a 5,000-record JSON sample with a \`messages\` array and role/content
fields. It reports Tamil, Sinhala and English and lists Tanglish/Singlish tags. Those are
publisher-provided descriptions; this script independently counts the local file supplied to it.

## Download

Install the Hugging Face CLI if it is not already available:

\`\`\`bash
python -m pip install -U huggingface_hub
hf download Chat2Find/Chat2Find-Instruct-Reasoning-Sample reasoning_instruct_sample_5k.jsonl \\
  --repo-type dataset --local-dir data/external/chat2find
\`\`\`

If the repository file name changes, inspect the dataset's Files tab and pass the downloaded
JSON/JSONL path to the audit script. Do not commit the raw dataset to Git.

## Run

\`\`\`bash
python -m scripts.audit_chat2find \\
  --input data/external/chat2find/reasoning_instruct_sample_5k.jsonl \\
  --output outputs/chat2find_audit.json \\
  --manual-sample-output outputs/chat2find_manual_review_sample.jsonl \\
  --per-label-sample 8 --seed 42
\`\`\`

The report records the input SHA-256, record/message counts, role counts, user-turn counts,
message-length distribution, tool-call indicators, Unicode script counts, and language
heuristics. The manual-review file contains a deterministic sample of user messages grouped
by heuristic label. Keep both generated outputs local; do not commit source text excerpts.

## Classification policy and limitations

- Tamil and Sinhala script labels are based on Unicode block counts.
- Latin-script text is not automatically labelled English.
- A small explicit transliteration lexicon produces \`latin_tanglish_heuristic\` or
  \`romanized_tamil_candidate\` candidates.
- These labels are not gold language annotations. Lexicon coverage is incomplete, and names,
  borrowed words, short utterances and other languages can cause false positives/negatives.
- A record's message count is not the same as conversational turn count. The report separately
  counts user messages; two or more user messages are treated as a conservative multi-user-turn
  indicator.
- Tool-call fields and tool-role messages are counted structurally; no claim is made that all
  such records are natural user-assistant conversations.
- Do not report heuristic Tanglish percentages as validated dataset composition. Manually review
  the stratified sample and revise the lexicon only with documented annotation decisions.

## Research-use decision

The sample can support exploratory analysis of Tamil/Sinhala/English message content and
within-record multi-turn structure. Its published schema does not provide persistent user IDs,
conversation-session IDs or timestamps. Therefore, it cannot directly support user-level splits,
chronological cross-session memory retrieval, or temporal leakage checks.

Do not fabricate user identities, sessions, timestamps or relevance labels. Do not treat this
sample as the thesis's primary long-term-memory benchmark.
