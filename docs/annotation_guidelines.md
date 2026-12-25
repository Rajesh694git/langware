# Annotation Guidelines: Cross-Session Memory Relevance

## Annotation task

Given a user's earlier conversation memories and a later query, identify every earlier memory that is relevant to answering the query in a personalized way.

## Labels

- **Relevant**: the memory provides information needed to answer the query or personalize the response.
- **Not relevant**: the memory does not help answer or personalize the response.
- **Insufficient history**: no available memory provides the requested information.

The stored dataset should preserve the complete list of relevant memory IDs. Do not select only the single most similar memory when multiple memories contribute complementary information.

## Procedure

1. Read the later query.
2. Read only memories belonging to the same pseudonymous user and timestamped before the query.
3. Identify memories that materially affect a correct personalized answer.
4. Mark all such memory IDs as relevant.
5. Write a short rationale in neutral language.
6. Note whether the query-memory relationship is same-language, cross-language, cross-script, code-mixed, or mixed-source.

## Edge cases

- A broad preference may be relevant to a specific recommendation query when it changes the recommendation.
- A memory that is topically similar but does not answer the query should not be marked relevant.
- If two memories express the same preference in different forms, both may be relevant; record both if the evaluation target is to recall both.
- Do not infer a user's language identity from a single message. Label the language/script of the text, not the person.
- Romanized Tamil should be labelled as Tamil or Tamil-English code-mixed according to the actual expression, with script recorded separately as Latin.
- If the query asks for a fact that was never supplied, use the insufficient-history label rather than inventing an answer.

## Quality control

- Use at least two annotators for a subset when feasible.
- Resolve disagreements with a documented adjudication rule.
- Report agreement and the number of adjudicated examples.
- Freeze final test labels before evaluating or tuning retrieval methods.
