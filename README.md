# Chatbot Response Ranking with Sentence Embeddings

This project studies response selection for open-domain dialogue. Given a short conversation history and ten candidate replies, the goal is to rank the true next response above nine distractors. The repository compares a sentence-embedding ranker against a TF-IDF baseline and reports `MRR`, `Recall@1`, `Recall@3`, and `Recall@5`.

The work is based on case study `3.9` from the NLP 2026 assignment list and uses the `OpenRL/daily_dialog` dataset as a reproducible benchmark.

## Project structure

- [01_data_and_sampling.ipynb](./01_data_and_sampling.ipynb) covers dataset loading, context construction, candidate generation, and validation checks.
- [02_response_ranking.ipynb](./02_response_ranking.ipynb) runs the ranking experiments, summarizes results, and rebuilds the poster.
- [response_ranking.py](./response_ranking.py) contains the reusable experiment code used by the notebooks.
- [poster/poster.png](./poster/poster.png) is the final poster export.

## Environment

The project was prepared for Python `3.12+`.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## How to run

1. Run [01_data_and_sampling.ipynb](./01_data_and_sampling.ipynb).
2. Run [02_response_ranking.ipynb](./02_response_ranking.ipynb) from top to bottom.

The second notebook generates:

- `outputs/metrics_summary.csv`
- `outputs/predictions_all.csv`
- `outputs/error_analysis.csv`
- `outputs/validation_checks.json`
- `outputs/results_summary.json`
- `figures/metric_comparison.png`
- `figures/context_effect.png`
- `figures/negative_effect.png`
- `poster/poster.html`
- `poster/poster.png`

If Chrome is available on `PATH`, the poster is exported to PNG automatically.

## Experimental setup

- Dataset: `OpenRL/daily_dialog`
- Main model: `sentence-transformers/all-mpnet-base-v2`
- Baseline: `TF-IDF + cosine similarity`
- Candidate set: `10` responses per sample
- Distractor settings: `mixed` and `random_only`
- Context settings: `last_1` and `last_3`
- Test subset size: `500` dialogues

## Results

On the saved run in this repository:

- The embedding model with `last_3` context and `mixed` negatives reached `MRR = 0.661` and `Recall@1 = 0.477`.
- The TF-IDF baseline on the same configuration reached `MRR = 0.391` and `Recall@1 = 0.166`.
- Using three previous turns improved ranking quality compared with a single-turn context.
- Mixed hard negatives made the task noticeably harder than random distractors, which makes the evaluation more realistic.

## Notes

- Candidate integrity checks and toy metric checks are included in `outputs/validation_checks.json` and `outputs/toy_metric_check.csv`.
- Generated experiment artifacts are ignored by git so the repository stays clean; they can be reproduced by rerunning the notebooks.
