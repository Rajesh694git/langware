# Langware: Language-Aware Long-Term Memory

Research prototype for language-aware retrieval of personalized memories in Tamil-English code-mixed conversational systems.

## Current implementation

- Validated structured memory records with normalized content and optional original source text/script metadata.
- Evaluation-query validation with query timestamps, language, script, and retrieval-condition labels.
- Cross-session relevance checks: same user, earlier timestamp, and different session.
- Keyword-overlap retrieval baseline.
- Multilingual E5 semantic retrieval with query/passage prefixes and normalized embeddings.
- Exact cosine ranking with per-user memory isolation.
- Shared experiment runner reporting macro Precision@K, Recall@K, F1, per-query rankings and question-type breakdowns.
- LongMemEval-S public benchmark adapter mapping conversation sessions to retrievable memory units and answer-session evidence to relevance labels.
- Dataset protocol, annotation guidelines and provenance manifest.
- GitHub Actions workflow to run pytest on pushes and pull requests.

The bundled examples are synthetic smoke-test data only. They are **not** a research dataset and cannot support research-quality conclusions.

## Setup

Python 3.11 is recommended.

```bash
conda create -n language_memory python=3.11 -y
conda activate language_memory
pip install -r requirements.txt
```

## Synthetic smoke-test

```bash
pytest -q
python -m src.experiments.run_baselines
```

## LongMemEval-S public benchmark

Download the official cleaned LongMemEval-S JSON from:
https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned

For example:

```bash
wget -O longmemeval_s_cleaned.json https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
```

Do not commit the raw dataset to this repository. Keep it in an untracked local data directory and record the exact file SHA-256 and download date.

Prepare the benchmark:

```bash
python -m src.data.longmemeval_adapter --input /path/to/longmemeval_s_cleaned.json --output-dir data/processed/longmemeval_s
```

Run the two retrieval baselines:

```bash
python -m src.experiments.run_baselines --memories data/processed/longmemeval_s/memories.json --queries data/processed/longmemeval_s/queries.json --top-k 5 --output outputs/longmemeval_s_baselines.json
```

See `docs/longmemeval_protocol.md` for benchmark scope, adapter assumptions, limitations and reporting rules.

## Dataset protocol

See:
- `docs/dataset_protocol.md` for Tamil-English dataset design, split strategy, privacy, and provenance.
- `docs/annotation_guidelines.md` for relevance annotation.
- `data/evaluation/dataset_manifest.json` for dataset status and intended coverage.

LongMemEval-S is an English conversation-session retrieval benchmark. It is a useful public baseline for long-term memory retrieval but does not, by itself, evaluate Tamil-English code-mixing or cross-script retrieval. Tamil-English datasets are language resources, not replacements for multi-session personal-memory histories.

## Research integrity

- Do not use synthetic smoke-test scores as research findings.
- Do not claim LongMemEval results until the official data has been downloaded and evaluated.
- Split by user for participant datasets; LongMemEval adapter isolates each question history as a pseudo-user.
- Do not tune retrieval weights on the test set.
- Record model revision, preprocessing, random seed, package versions, run date and hardware.
- Treat language match as a candidate signal, not an assumption that same-language retrieval is always better.
- Keep memory extraction fixed when comparing retrieval methods.
- Verify dataset licence and attribution at the source before redistribution.

## Project layout

```text
data/
  raw/          # synthetic examples; public raw benchmark stays untracked
  processed/    # generated benchmark adapter output
  evaluation/   # queries, relevance labels, and dataset manifest
docs/           # dataset protocols and annotation guidelines
src/
  data/         # schema, loaders and public benchmark adapters
  embeddings/   # multilingual embedding adapter
  retrieval/    # lexical and semantic baselines
  evaluation/   # ranking metrics
  experiments/  # reproducible experiment entry points
tests/
.github/
  workflows/
```
