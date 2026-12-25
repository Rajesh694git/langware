# Tamil-English Cross-Session Memory Dataset Protocol

## 1. Purpose

Create an evaluation set for the research question: does language-aware retrieval improve the retrieval of relevant long-term user memories when a later query differs linguistically from the session in which the memory was expressed?

This is a protocol, not a claim that a completed dataset exists.

## 2. Unit of evaluation

One evaluation example consists of:
- A user identity.
- A chronological set of stored memory records from earlier sessions.
- A later query from a different session.
- One or more human-annotated relevant memory IDs.
- Language, script, and retrieval-condition metadata.

The system must retrieve only memories belonging to the query user and available before the query timestamp.

## 3. Memory record

Required fields:
- `memory_id`: unique record identifier.
- `user_id`: pseudonymous user identifier.
- `content`: concise normalized memory statement used by the initial retrievers.
- `category`: preference, interest, fact, or another documented category.
- `language`: language label, initially `en`, `ta`, or `ta-en`.
- `session_id`: pseudonymous conversation-session identifier.
- `timestamp`: timezone-aware ISO-8601 timestamp.

Recommended metadata:
- `source_text`: original user expression, retained without rewriting.
- `script`: latin, tamil, or mixed.
- `topic`: short topic/entity label.

Keeping `source_text` separate from `content` lets later experiments compare retrieval over the original expression and a normalized memory without losing the linguistic evidence.

## 4. Query record

Required fields:
- `query_id`, `user_id`, `query`, `language`, `script`.
- `session_id` and timezone-aware `query_timestamp`.
- `query_type`: documented retrieval condition.
- `relevant_memory_ids`: all memory records judged necessary to answer the query using the available history.

For cross-session evaluation, every relevant memory must belong to the same user, come from a different earlier session, and have a timestamp earlier than the query.

## 5. Retrieval conditions

Tag examples using these dimensions rather than treating every Tanglish example as equivalent:
- Same-language: query and relevant memory use the same language label.
- Cross-language: query and relevant memory use different language labels.
- Cross-script: semantically related content appears in different scripts, such as Tamil script and Roman transliteration.
- Code-mixed: one expression contains both Tamil and English.
- Mixed-source: one query has relevant memories expressed in more than one language.

A query may carry more than one condition in the final annotation design. The current JSON uses a single `query_type` string for the smoke-test examples; the schema can be expanded to a list before the full annotation round.

## 6. Split strategy and leakage prevention

- Split by user, not by individual query, so one user's memories do not appear across train/development/test partitions.
- Keep all sessions belonging to one user in a single split.
- Do not place paraphrases of test queries in the development set.
- Freeze the test set and relevance labels before tuning language-aware score weights.
- Keep model selection and hyperparameter tuning on development data only.

## 7. Annotation

Annotators should see the earlier session history and the later query, but should not see model rankings.
For each query, annotate all memory IDs that materially contribute to answering it. Record a short rationale and allow an explicit no-relevant-memory label when the history does not contain an answer.
Use two annotators for the evaluation subset where feasible; resolve disagreements and report agreement.

## 8. Privacy and consent

Use authored examples, appropriately licensed public data, or participant-contributed conversations with informed consent. Remove direct identifiers and sensitive personal information. Do not scrape private conversations or include real personal facts without a documented lawful basis and consent.

## 9. Dataset release and provenance

Maintain a dataset card recording collection source, consent/licence, language coverage, script coverage, annotation process, split counts, known limitations, and version. Keep source conversations separate from the sanitized research records.

## 10. Current status

The repository currently contains only synthetic smoke-test examples. These examples validate the software pipeline and are not a benchmark, participant dataset, or experimental evidence.
