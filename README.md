# Language-Aware Long-Term Memory

Research prototype for evaluating language-aware retrieval of personalized memories in Tamil-English code-mixed conversational systems.

## Research objective

Compare:
1. Keyword retrieval
2. Conventional multilingual semantic retrieval
3. Language-aware retrieval using semantic, language, contextual, and temporal signals

The retrieval method is the primary experimental variable. Memory extraction and response generation should remain fixed across comparisons.

## Current status

This repository contains the initial project scaffold, a small synthetic smoke-test dataset, memory schema, dataset loader, baseline retrievers, metrics, and tests. The sample data is for pipeline validation only; it is **not** a research dataset and must not be used to claim experimental findings.

## Setup

Python 3.11 is recommended.

```bash
conda create -n language_memory python=3.11 -y
conda activate language_memory
pip install -r requirements.txt
```

For the first CPU-compatible run:

```bash
python -m src.experiments.run_baselines
pytest -q
```

FAISS and GPU-specific PyTorch configuration will be added after checking the target machine and selected embedding models. The initial semantic baseline uses Sentence Transformers and cosine similarity, which keeps the first experiment easy to inspect.

## Project layout

```text
data/
  raw/          # source conversations / memories
  processed/    # normalized memory records
  evaluation/   # queries and ground-truth relevant memory IDs
src/
  data/         # schema and dataset loading
  embeddings/   # embedding model adapter
  retrieval/    # keyword and semantic baselines
  evaluation/   # ranking metrics
  experiments/  # reproducible experiment entry points
tests/
```

## Data format

Memory records are JSON objects with `memory_id`, `user_id`, `content`, `category`, `language`, `session_id`, `timestamp`, and optional `topic`.

Evaluation records contain `query_id`, `user_id`, `query`, `language`, `session_id`, and `relevant_memory_ids`.

## Research integrity notes

- Keep train/development/test splits separate once a real dataset is assembled.
- Avoid putting near-duplicate paraphrases of a test query in the embedding model prompt or memory content.
- Record model name, model revision, preprocessing, random seed, and hardware for every run.
- Do not tune scoring weights on the test set.
- Treat language labels as metadata; do not assume that a language match is always beneficial. Cross-lingual retrieval is a target capability.
- The initial sample is synthetic and only verifies that the code runs.

## Next steps

1. Confirm data schema and annotation guidelines.
2. Build a documented Tamil-English evaluation set with session boundaries and relevance labels.
3. Evaluate candidate multilingual embedding models on the same query-memory pairs.
4. Add FAISS indexing and compare it with exact cosine ranking.
5. Implement language-aware scoring and ablation experiments.
