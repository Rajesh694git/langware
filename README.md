# Langware: Language-Aware Long-Term Memory

Research prototype for language-aware retrieval of personalized memories in Tamil-English code-mixed conversational systems.

## Current implementation

- Validated structured memory records with normalized content and optional original source text/script metadata.
- Evaluation-query validation with query timestamps, language, script, and retrieval-condition labels.
- Cross-session relevance checks: same user, earlier timestamp, and different session.
- Keyword-overlap retrieval baseline.
- Multilingual E5 semantic retrieval with query/passage prefixes and normalized embeddings.
- Exact cosine ranking with per-user memory isolation.
- Shared experiment runner reporting macro Precision@K, Recall@K, F1, and per-query rankings.
- JSON experiment output.
- Dataset protocol and annotation guidelines.
- GitHub Actions workflow to run pytest on pushes and pull requests.

The bundled examples are synthetic smoke-test data only. They are **not** a research dataset and cannot support research-quality conclusions.

## Setup

Python 3.11 is recommended.

```bash
conda create -n language_memory python=3.11 -y
conda activate language_memory
pip install -r requirements.txt
```

## Run

```bash
pytest -q
python -m src.experiments.run_baselines
```

The first semantic run downloads `intfloat/multilingual-e5-small` from Hugging Face. It can run on CPU, although inference may be slower.

```bash
python -m src.experiments.run_baselines --model intfloat/multilingual-e5-small --top-k 5 --output outputs/e5_small.json
```

## Dataset protocol

See:
- `docs/dataset_protocol.md` for dataset design, split strategy, privacy, and provenance.
- `docs/annotation_guidelines.md` for relevance annotation.
- `data/evaluation/dataset_manifest.json` for current dataset status and intended coverage.

The evaluation unit is a later query linked to relevant memories from the same user's earlier sessions. The validator rejects unknown IDs, cross-user labels, same-session labels, and memories timestamped after the query.

## Project layout

```text
data/
  raw/          # source memories (synthetic examples at present)
  processed/    # normalized records
  evaluation/   # queries, relevance labels, and dataset manifest
docs/           # dataset protocol and annotation guidelines
src/
  data/         # schema and loading
  embeddings/   # multilingual embedding adapter
  retrieval/    # lexical and semantic baselines
  evaluation/   # ranking metrics
  experiments/  # reproducible experiment entry points
tests/
.github/
  workflows/    # continuous integration
```

## Research integrity

- Do not use synthetic smoke-test scores as research findings.
- Split by user to prevent user-level leakage across train/development/test.
- Do not tune retrieval weights on the test set.
- Record model revision, preprocessing, random seed, and hardware.
- Treat language match as a candidate signal, not an assumption that same-language retrieval is always better.
- Keep memory extraction fixed when comparing retrieval methods.
- Use authored, appropriately licensed, or consented data; remove direct identifiers and sensitive personal information.

## Next milestone

Collect or author a consented/licensed Tamil-English cross-session dataset, annotate relevance, freeze user-level splits, then compare multilingual embedding candidates on identical examples before implementing and tuning language-aware scoring.
