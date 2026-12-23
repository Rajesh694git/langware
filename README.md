# Langware: Language-Aware Long-Term Memory

Research prototype for evaluating language-aware retrieval of personalized memories in Tamil-English code-mixed conversational systems.

## Research objective

Compare:
1. Keyword retrieval.
2. Conventional multilingual semantic retrieval.
3. Language-aware retrieval using semantic, language, contextual, and temporal signals.

The retrieval method is the primary experimental variable. Memory extraction and response generation should remain fixed across comparisons.

## Implemented pipeline

- Structured memory schema with validation.
- JSON memory and evaluation-query loaders.
- Ground-truth reference validation.
- Keyword-overlap retrieval baseline.
- Multilingual E5 semantic retrieval using query/passage prefixes, normalized embeddings, and exact cosine similarity.
- Shared evaluation runner reporting macro Precision@K, Recall@K, and F1.
- JSON experiment output with per-query rankings.
- Unit tests for data validation and semantic retrieval. Semantic retriever tests use deterministic fake vectors and do not download a model.

The sample records are synthetic smoke-test data only. They are **not** a research dataset and must not be used to claim experimental findings.

## Setup

Python 3.11 is recommended.

```bash
conda create -n language_memory python=3.11 -y
conda activate language_memory
pip install -r requirements.txt
```

## Run baseline comparison

```bash
python -m src.experiments.run_baselines
pytest -q
```

The first semantic run downloads `intfloat/multilingual-e5-small` from Hugging Face. Inference can run on CPU, though it may be slower. Override the model and output path:

```bash
python -m src.experiments.run_baselines --model intfloat/multilingual-e5-small --top-k 5 --output outputs/e5_small.json
```

## Project layout

```text
data/
  raw/          # source conversations / memories
  processed/    # normalized memory records
  evaluation/   # queries and ground-truth relevant memory IDs
src/
  data/         # schema and dataset loading
  embeddings/   # embedding model adapter
  retrieval/    # keyword and semantic retrieval
  evaluation/   # ranking metrics
  experiments/  # reproducible experiment entry points
tests/
```

## Research integrity

- Keep development and test splits separate once a real dataset is assembled.
- Do not tune scoring weights on the test set.
- Record model name/revision, preprocessing, random seed, and hardware for every run.
- Treat language labels as metadata; a language match is not always beneficial. Cross-lingual retrieval is a target capability.
- Keep memory extraction fixed across retrieval comparisons.
- The synthetic sample only checks that the pipeline executes; it is not evidence of model quality.

## Next research milestones

1. Assemble and document a Tamil-English cross-session memory evaluation dataset.
2. Compare multilingual embedding candidates on identical query-memory pairs.
3. Add approximate nearest-neighbor indexing and compare it with exact cosine ranking.
4. Implement language-aware scoring and ablation experiments.
