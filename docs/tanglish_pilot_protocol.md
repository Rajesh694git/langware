# Tamil-English Cross-Lingual Retrieval Pilot

## Purpose
A small, human-authored **synthetic pilot** to check whether retrieval can find a memory when a later query uses a different language or script. It is not a naturalistic user study, public benchmark, or evidence of population-level performance.

## Dataset
- 32 query cases based on 8 simple personal-fact categories.
- 96 memory records: one relevant memory and two distractors per query/user.
- Every query occurs in a later session than its relevant memory.
- Four conditions, eight cases each: Tanglish memory -> English query; Tamil-script memory -> English query; English memory -> Tanglish query; English memory -> Tamil-script query.
- Each query has one manually assigned relevant memory ID and expected answer. All records are marked synthetic.

## Compared methods
1. Keyword token-overlap baseline.
2. Multilingual semantic retrieval using `intfloat/multilingual-e5-small`.
3. Metadata-conditioned semantic retrieval using the same E5 model, with language/script metadata prepended to memory and query text.

The third method is an exploratory metadata-prefix ablation. It does not transliterate, translate or normalize Tamil/Tanglish. A gain would only show that metadata prefixes help on this controlled pilot; it would not establish generalization to natural conversations.

## Metrics
Macro Precision@K, Recall@K and F1 at K=1, 3 and 5, overall and by condition. Inspect per-query rankings and failures. Since each query has one relevant memory, Recall@K is equivalent to hit-rate@K.

## Controls and limitations
- User isolation and strict timestamp filtering are required.
- Query/evidence pairs are manually authored translations/paraphrases and may be simpler than natural code-mixed conversations.
- The dataset is small and balanced; significance testing is not meaningful at this size.
- Distractors are limited and may not represent realistic memory stores.
- This is a smoke-test pilot, not an externally validated benchmark.
- Do not repeatedly tune on this pilot and report it as independently evaluated.

## Next validation
Build a larger independently reviewed dataset from consented or appropriately licensed conversations. Use at least two annotators, adjudicate disagreements, include naturalistic paraphrases/code-switching, and keep a held-out test split untouched during development.
