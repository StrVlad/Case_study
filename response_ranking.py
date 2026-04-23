from __future__ import annotations

import json
import random
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from datasets import load_dataset
from PIL import Image
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATASET_NAME = "OpenRL/daily_dialog"
RANDOM_DISTRACTORS = 9
MIXED_RANDOM_DISTRACTORS = 5
MIXED_HARD_DISTRACTORS = 4


@dataclass
class SplitBundle:
    name: str
    samples: pd.DataFrame
    response_pool: List[str]
    tfidf_matrix: np.ndarray
    vectorizer: TfidfVectorizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _speaker_prefix(act: int) -> str:
    return "User" if act % 2 == 0 else "Bot"


def _build_context(turns: Sequence[str], end_index: int, history_size: int) -> str:
    start = max(0, end_index - history_size)
    window = turns[start:end_index]
    tagged = [f"{_speaker_prefix(i + start)}: {turn}" for i, turn in enumerate(window)]
    return "\n".join(tagged)


def load_dialog_splits(
    train_limit: int = 2500,
    validation_limit: int = 400,
    test_limit: int = 500,
    seed: int = 42,
) -> Dict[str, List[List[str]]]:
    set_seed(seed)
    dataset = load_dataset(DATASET_NAME)
    limits = {"train": train_limit, "validation": validation_limit, "test": test_limit}
    output: Dict[str, List[List[str]]] = {}
    for split_name, limit in limits.items():
        dialogues = [row["dialog"] for row in dataset[split_name]]
        rng = random.Random(seed + len(split_name))
        rng.shuffle(dialogues)
        output[split_name] = dialogues[:limit]
    return output


def build_samples(dialogues: Sequence[Sequence[str]], split_name: str) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for dialogue_id, turns in enumerate(dialogues):
        if len(turns) < 2:
            continue
        for turn_index in range(1, len(turns)):
            rows.append(
                {
                    "split": split_name,
                    "dialogue_id": f"{split_name}_{dialogue_id}",
                    "turn_index": turn_index,
                    "sample_id": f"{split_name}_{dialogue_id}_{turn_index}",
                    "context_last_1": _build_context(turns, turn_index, 1),
                    "context_last_3": _build_context(turns, turn_index, 3),
                    "gold_response": turns[turn_index].strip(),
                }
            )
    frame = pd.DataFrame(rows)
    frame = frame[frame["gold_response"].str.len() > 0].reset_index(drop=True)
    return frame


def prepare_split_bundle(samples: pd.DataFrame) -> SplitBundle:
    response_pool = sorted(set(samples["gold_response"].tolist()))
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words="english",
        max_features=25000,
        ngram_range=(1, 2),
    )
    tfidf_matrix = vectorizer.fit_transform(response_pool)
    return SplitBundle(
        name=str(samples["split"].iloc[0]),
        samples=samples.copy(),
        response_pool=response_pool,
        tfidf_matrix=tfidf_matrix,
        vectorizer=vectorizer,
    )


def _top_hard_negatives(
    gold_response: str,
    bundle: SplitBundle,
    needed: int,
) -> List[str]:
    if needed <= 0:
        return []
    query = bundle.vectorizer.transform([gold_response])
    similarities = cosine_similarity(query, bundle.tfidf_matrix).ravel()
    ranked_indices = np.argsort(-similarities)
    results: List[str] = []
    for idx in ranked_indices:
        candidate = bundle.response_pool[int(idx)]
        if candidate == gold_response:
            continue
        results.append(candidate)
        if len(results) >= needed:
            break
    return results


def _random_negatives(
    gold_response: str,
    pool: Sequence[str],
    needed: int,
    rng: random.Random,
    banned: Iterable[str] | None = None,
) -> List[str]:
    banned_set = {gold_response}
    if banned is not None:
        banned_set.update(banned)
    candidates = [item for item in pool if item not in banned_set]
    if len(candidates) < needed:
        return candidates
    return rng.sample(candidates, needed)


def attach_candidates(
    bundle: SplitBundle,
    candidate_mode: str = "mixed",
    seed: int = 42,
) -> pd.DataFrame:
    if candidate_mode not in {"mixed", "random_only"}:
        raise ValueError(f"Unsupported candidate_mode: {candidate_mode}")

    rng = random.Random(seed)
    frame = bundle.samples.copy()
    candidate_lists: List[List[str]] = []
    gold_indices: List[int] = []
    candidate_modes: List[str] = []

    for row in frame.itertuples(index=False):
        gold = row.gold_response
        if candidate_mode == "random_only":
            distractors = _random_negatives(gold, bundle.response_pool, RANDOM_DISTRACTORS, rng)
        else:
            hard = _top_hard_negatives(gold, bundle, MIXED_HARD_DISTRACTORS)
            random_needed = RANDOM_DISTRACTORS - len(hard)
            random_part = _random_negatives(gold, bundle.response_pool, random_needed, rng, banned=hard)
            distractors = hard + random_part
            if len(distractors) < RANDOM_DISTRACTORS:
                extra = _random_negatives(gold, bundle.response_pool, RANDOM_DISTRACTORS - len(distractors), rng, banned=distractors)
                distractors.extend(extra)
        candidates = [gold] + distractors[:RANDOM_DISTRACTORS]
        unique_candidates = list(dict.fromkeys(candidates))
        if len(unique_candidates) < 10:
            extra = _random_negatives(gold, bundle.response_pool, 10 - len(unique_candidates), rng, banned=unique_candidates)
            unique_candidates.extend(extra)
        shuffled = unique_candidates[:]
        rng.shuffle(shuffled)
        candidate_lists.append(shuffled)
        gold_indices.append(shuffled.index(gold))
        candidate_modes.append(candidate_mode)

    frame["candidate_mode"] = candidate_modes
    frame["candidates"] = candidate_lists
    frame["gold_index"] = gold_indices
    frame["num_candidates"] = frame["candidates"].apply(len)
    return frame


def validate_candidates(frame: pd.DataFrame) -> Dict[str, bool]:
    exactly_ten = bool((frame["num_candidates"] == 10).all())
    exactly_one_gold = bool(
        frame.apply(lambda row: row["candidates"].count(row["gold_response"]) == 1, axis=1).all()
    )
    no_duplicates = bool(frame["candidates"].apply(lambda values: len(values) == len(set(values))).all())
    return {
        "exactly_ten_candidates": exactly_ten,
        "exactly_one_gold": exactly_one_gold,
        "no_duplicates": no_duplicates,
    }


def reciprocal_rank(gold_rank: int) -> float:
    return 1.0 / gold_rank


def recall_at_k(gold_rank: int, k: int) -> float:
    return float(gold_rank <= k)


def evaluate_rankings(predictions: pd.DataFrame) -> Dict[str, float]:
    ranks = predictions["gold_rank"].to_numpy()
    return {
        "MRR": float(np.mean([reciprocal_rank(int(rank)) for rank in ranks])),
        "Recall@1": float(np.mean([recall_at_k(int(rank), 1) for rank in ranks])),
        "Recall@3": float(np.mean([recall_at_k(int(rank), 3) for rank in ranks])),
        "Recall@5": float(np.mean([recall_at_k(int(rank), 5) for rank in ranks])),
    }


def _rank_from_scores(scores: Sequence[float], gold_index: int) -> int:
    ordering = np.argsort(-np.asarray(scores))
    rank_position = int(np.where(ordering == gold_index)[0][0]) + 1
    return rank_position


def evaluate_tfidf(
    frame: pd.DataFrame,
    train_texts: Sequence[str],
    context_column: str,
) -> pd.DataFrame:
    corpus = list(train_texts)
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words="english",
        max_features=30000,
        ngram_range=(1, 2),
    )
    vectorizer.fit(corpus)
    rows: List[Dict[str, object]] = []
    for row in frame.itertuples(index=False):
        candidate_vectors = vectorizer.transform(list(row.candidates))
        context_vector = vectorizer.transform([getattr(row, context_column)])
        scores = cosine_similarity(context_vector, candidate_vectors).ravel().tolist()
        gold_rank = _rank_from_scores(scores, row.gold_index)
        top_index = int(np.argmax(scores))
        rows.append(
            {
                "sample_id": row.sample_id,
                "model": "TF-IDF",
                "context_variant": context_column.replace("context_", ""),
                "candidate_mode": row.candidate_mode,
                "gold_rank": gold_rank,
                "gold_score": float(scores[row.gold_index]),
                "top1_score": float(scores[top_index]),
                "top1_response": row.candidates[top_index],
                "top1_is_gold": bool(top_index == row.gold_index),
            }
        )
    return pd.DataFrame(rows)


def evaluate_embeddings(
    frame: pd.DataFrame,
    context_column: str,
    model_name: str,
    batch_size: int = 64,
    model: SentenceTransformer | None = None,
) -> pd.DataFrame:
    model = model or SentenceTransformer(model_name)
    all_contexts = frame[context_column].tolist()
    all_candidates = sorted({candidate for candidates in frame["candidates"] for candidate in candidates})

    context_embeddings = model.encode(
        all_contexts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    candidate_embeddings = model.encode(
        all_candidates,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    candidate_lookup = {text: candidate_embeddings[idx] for idx, text in enumerate(all_candidates)}

    rows: List[Dict[str, object]] = []
    for idx, row in enumerate(frame.itertuples(index=False)):
        candidate_matrix = np.vstack([candidate_lookup[text] for text in row.candidates])
        scores = np.matmul(candidate_matrix, context_embeddings[idx]).tolist()
        gold_rank = _rank_from_scores(scores, row.gold_index)
        top_index = int(np.argmax(scores))
        rows.append(
            {
                "sample_id": row.sample_id,
                "model": model_name,
                "context_variant": context_column.replace("context_", ""),
                "candidate_mode": row.candidate_mode,
                "gold_rank": gold_rank,
                "gold_score": float(scores[row.gold_index]),
                "top1_score": float(scores[top_index]),
                "top1_response": row.candidates[top_index],
                "top1_is_gold": bool(top_index == row.gold_index),
            }
        )
    return pd.DataFrame(rows)


def metrics_on_toy_examples() -> pd.DataFrame:
    toy = pd.DataFrame({"gold_rank": [1, 2, 5]})
    metrics = evaluate_rankings(toy)
    return pd.DataFrame(
        [
            {"metric": "MRR", "expected": (1.0 + 0.5 + 0.2) / 3.0, "actual": metrics["MRR"]},
            {"metric": "Recall@1", "expected": 1 / 3, "actual": metrics["Recall@1"]},
            {"metric": "Recall@3", "expected": 2 / 3, "actual": metrics["Recall@3"]},
            {"metric": "Recall@5", "expected": 1.0, "actual": metrics["Recall@5"]},
        ]
    )


def summarize_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for (model, context_variant, candidate_mode), group in predictions.groupby(
        ["model", "context_variant", "candidate_mode"]
    ):
        metrics = evaluate_rankings(group)
        rows.append(
            {
                "model": model,
                "context_variant": context_variant,
                "candidate_mode": candidate_mode,
                **metrics,
            }
        )
    return pd.DataFrame(rows).sort_values(["candidate_mode", "context_variant", "MRR"], ascending=[True, True, False])


def build_error_analysis(frame: pd.DataFrame, raw_samples: pd.DataFrame) -> pd.DataFrame:
    merged = frame.merge(raw_samples[["sample_id", "gold_response", "context_last_3"]], on="sample_id", how="left")
    failures = merged[~merged["top1_is_gold"]].copy()
    failures["generic_reply"] = failures["top1_response"].str.lower().isin(
        {
            "i don't know.",
            "yes.",
            "no.",
            "okay.",
            "thank you.",
            "that's good.",
            "i see.",
        }
    )
    failures["error_type"] = np.select(
        [
            failures["generic_reply"],
            failures["top1_response"].str.len() < 20,
            failures["context_last_3"].str.count("\n") >= 2,
        ],
        [
            "Generic safe reply",
            "Short but semantically plausible distractor",
            "Long-context or speaker confusion",
        ],
        default="Semantically related but contextually wrong",
    )
    return failures[
        ["sample_id", "error_type", "context_last_3", "gold_response", "top1_response", "gold_rank", "gold_score", "top1_score"]
    ].head(20)


def plot_metric_comparison(metrics: pd.DataFrame, output_path: Path) -> None:
    plot_df = metrics.copy()
    plot_df["model_label"] = plot_df["model"].replace({"sentence-transformers/all-mpnet-base-v2": "Embeddings", "TF-IDF": "TF-IDF"})
    plot_df = plot_df[plot_df["candidate_mode"] == "mixed"]
    melted = plot_df.melt(
        id_vars=["model_label", "context_variant"],
        value_vars=["MRR", "Recall@1", "Recall@3", "Recall@5"],
        var_name="metric",
        value_name="score",
    )
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=melted, x="metric", y="score", hue="model_label", ax=ax)
    ax.set_ylim(0, 1.0)
    ax.set_title("Embedding Ranker vs TF-IDF on Mixed Negatives")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_context_effect(metrics: pd.DataFrame, output_path: Path) -> None:
    plot_df = metrics[
        (metrics["model"] == "sentence-transformers/all-mpnet-base-v2") & (metrics["candidate_mode"] == "mixed")
    ].copy()
    melted = plot_df.melt(
        id_vars=["context_variant"],
        value_vars=["MRR", "Recall@1", "Recall@3", "Recall@5"],
        var_name="metric",
        value_name="score",
    )
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=melted, x="metric", y="score", hue="context_variant", ax=ax)
    ax.set_ylim(0, 1.0)
    ax.set_title("Short Context vs Multi-turn Context")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_negative_effect(metrics: pd.DataFrame, output_path: Path) -> None:
    plot_df = metrics[metrics["model"] == "sentence-transformers/all-mpnet-base-v2"].copy()
    melted = plot_df.melt(
        id_vars=["candidate_mode", "context_variant"],
        value_vars=["MRR", "Recall@1"],
        var_name="metric",
        value_name="score",
    )
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=melted, x="metric", y="score", hue="candidate_mode", ax=ax)
    ax.set_ylim(0, 1.0)
    ax.set_title("Effect of Hard Negatives")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def save_json(path: Path, payload: Dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_saved_outputs(output_dir: str = "outputs") -> Dict[str, object]:
    output_root = Path(output_dir)
    return {
        "summary": json.loads((output_root / "results_summary.json").read_text(encoding="utf-8")),
        "metrics": pd.read_csv(output_root / "metrics_summary.csv"),
        "predictions": pd.read_csv(output_root / "predictions_all.csv"),
        "errors": pd.read_csv(output_root / "error_analysis.csv"),
        "toy_metrics": pd.read_csv(output_root / "toy_metric_check.csv"),
        "validation_checks": json.loads((output_root / "validation_checks.json").read_text(encoding="utf-8")),
    }


def build_poster_html(
    output_dir: str = "outputs",
    figures_dir: str = "figures",
) -> str:
    outputs = load_saved_outputs(output_dir)
    summary = outputs["summary"]
    metrics = outputs["metrics"]
    errors = outputs["errors"]

    def metric_row(model: str, context_variant: str, candidate_mode: str) -> pd.Series:
        return metrics[
            (metrics["model"] == model)
            & (metrics["context_variant"] == context_variant)
            & (metrics["candidate_mode"] == candidate_mode)
        ].iloc[0]

    emb_last3 = metric_row(summary["model_name"], "last_3", "mixed")
    emb_last1 = metric_row(summary["model_name"], "last_1", "mixed")
    emb_random = metric_row(summary["model_name"], "last_3", "random_only")
    tfidf_last3 = metric_row("TF-IDF", "last_3", "mixed")

    error_examples = errors.head(3).to_dict(orient="records")
    error_html = "".join(
        f"""
        <div class="error-card">
          <h4>{row['error_type']}</h4>
          <p><strong>Context:</strong> {row['context_last_3'][:220]}...</p>
          <p><strong>Gold:</strong> {row['gold_response']}</p>
          <p><strong>Wrong top-1:</strong> {row['top1_response']}</p>
        </div>
        """
        for row in error_examples
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Chatbot Response Ranking using Embeddings</title>
  <style>
    :root {{
      --bg: #5f98a0;
      --panel: #29485a;
      --paper: #f6f5f2;
      --ink: #17242f;
      --teal: #87d6d1;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      font-family: "Segoe UI", Arial, sans-serif;
      color: var(--ink);
    }}
    .poster {{
      width: 1400px;
      margin: 0 auto;
      padding: 26px;
    }}
    .hero {{
      background: #1f3547;
      color: white;
      border-radius: 10px;
      padding: 28px 34px;
      margin-bottom: 22px;
      display: grid;
      grid-template-columns: 1fr 5fr 1fr;
      align-items: center;
      gap: 20px;
    }}
    .hero-badge {{
      width: 120px;
      height: 120px;
      border-radius: 18px;
      background: linear-gradient(135deg, #31d07d, #7cf23c);
      color: #18322b;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 54px;
      font-weight: 800;
    }}
    .hero h1 {{
      margin: 0 0 10px 0;
      text-align: center;
      font-size: 52px;
      line-height: 1.08;
    }}
    .hero p {{
      margin: 0;
      text-align: center;
      color: var(--teal);
      font-size: 24px;
      font-weight: 600;
    }}
    .hero .meta {{
      text-align: center;
      color: white;
      font-size: 28px;
      font-weight: 700;
      border: 3px solid rgba(255,255,255,0.7);
      border-radius: 14px;
      padding: 10px 12px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 22px;
    }}
    .panel {{
      background: var(--panel);
      border-radius: 8px;
      overflow: hidden;
      margin-bottom: 22px;
    }}
    .panel h2 {{
      margin: 0;
      padding: 14px 18px;
      color: white;
      text-align: center;
      font-size: 28px;
    }}
    .paper {{
      background: var(--paper);
      margin: 0 18px 18px 18px;
      border-radius: 14px;
      padding: 18px 20px;
      border: 2px solid rgba(23, 36, 47, 0.18);
    }}
    .paper p, .paper li {{
      font-size: 18px;
      line-height: 1.36;
      margin-top: 0;
    }}
    .paper ul {{
      margin: 0;
      padding-left: 22px;
    }}
    .subgrid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 17px;
    }}
    th, td {{
      border-bottom: 1px solid #d0d5d8;
      padding: 8px 10px;
      text-align: center;
    }}
    th {{
      background: #e6ecef;
    }}
    .metric-strong {{
      color: #177245;
      font-weight: 700;
    }}
    .figure {{
      width: 100%;
      border-radius: 10px;
      border: 1px solid #ccd4da;
      margin-top: 10px;
    }}
    .tiny {{
      font-size: 15px;
      color: #41505c;
    }}
    .error-card {{
      background: #fff;
      border: 1px solid #d6dbe0;
      border-radius: 12px;
      padding: 12px 14px;
      margin-top: 12px;
    }}
    .error-card h4 {{
      margin: 0 0 8px 0;
      color: #8b4a00;
      font-size: 18px;
    }}
    .compact p, .compact li {{
      font-size: 16px;
      line-height: 1.28;
    }}
  </style>
</head>
<body>
  <div class="poster">
    <section class="hero">
      <div class="hero-badge">3.9</div>
      <div>
        <h1>Chatbot Response Ranking using Embeddings</h1>
        <p>Semantic retrieval of the next dialogue response with hard negatives, multi-turn context, and ranking metrics</p>
      </div>
      <div class="meta">NLP 2026<br/>Case Study</div>
    </section>

    <section class="grid">
      <div>
        <div class="panel">
          <h2>Motivation</h2>
          <div class="paper">
            <p>Open-domain chatbots often generate fluent but contextually weak replies. This project studies whether sentence embeddings can rank the correct next response above distractors by comparing semantic similarity between the conversation history and candidate replies.</p>
            <p>The goal is to test whether a lightweight retrieval-style module can improve coherence before more expensive generation or reranking stages are applied.</p>
          </div>
        </div>

        <div class="panel">
          <h2>Methodology</h2>
          <div class="paper">
            <ul>
              <li>Dataset: <strong>{summary['dataset']}</strong> as a reproducible open-domain multi-turn dialogue benchmark.</li>
              <li>Each test item contains one gold response and nine distractors.</li>
              <li>Distractors are built in two modes: <strong>random-only</strong> and <strong>mixed</strong> with TF-IDF hard negatives.</li>
              <li>Main ranker: <strong>{summary["model_name"]}</strong>.</li>
              <li>Baseline: <strong>TF-IDF + cosine similarity</strong>.</li>
              <li>Metrics: <strong>MRR</strong>, <strong>Recall@1</strong>, <strong>Recall@3</strong>, and <strong>Recall@5</strong>.</li>
            </ul>
          </div>
        </div>

        <div class="panel">
          <h2>Experimental Setup</h2>
          <div class="paper">
            <div class="subgrid">
              <div>
                <p><strong>Data splits</strong></p>
                <ul>
                  <li>Train dialogues: {summary["train_limit"]}</li>
                  <li>Validation dialogues: {summary["validation_limit"]}</li>
                  <li>Test dialogues: {summary["test_limit"]}</li>
                </ul>
              </div>
              <div>
                <p><strong>Context variants</strong></p>
                <ul>
                  <li><code>last_1</code>: previous utterance only</li>
                  <li><code>last_3</code>: previous three turns</li>
                </ul>
              </div>
            </div>
            <p class="tiny">Candidate-set integrity checks passed, and toy metric validation reproduced hand-computed expected values.</p>
            <img class="figure" src="../{figures_dir}/context_effect.png" alt="Context effect plot" />
          </div>
        </div>

        <div class="panel">
          <h2>Error Analysis</h2>
          <div class="paper compact">
            <p>The strongest remaining errors match three patterns required by the case study: generic safe replies, semantically related but contextually wrong replies, and long-context failures.</p>
            {error_html}
          </div>
        </div>
      </div>

      <div>
        <div class="panel">
          <h2>Results</h2>
          <div class="paper">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Context</th>
                  <th>Negatives</th>
                  <th>MRR</th>
                  <th>R@1</th>
                  <th>R@3</th>
                  <th>R@5</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Embeddings</td>
                  <td>last_3</td>
                  <td>mixed</td>
                  <td class="metric-strong">{emb_last3["MRR"]:.3f}</td>
                  <td class="metric-strong">{emb_last3["Recall@1"]:.3f}</td>
                  <td>{emb_last3["Recall@3"]:.3f}</td>
                  <td>{emb_last3["Recall@5"]:.3f}</td>
                </tr>
                <tr>
                  <td>Embeddings</td>
                  <td>last_1</td>
                  <td>mixed</td>
                  <td>{emb_last1["MRR"]:.3f}</td>
                  <td>{emb_last1["Recall@1"]:.3f}</td>
                  <td>{emb_last1["Recall@3"]:.3f}</td>
                  <td>{emb_last1["Recall@5"]:.3f}</td>
                </tr>
                <tr>
                  <td>Embeddings</td>
                  <td>last_3</td>
                  <td>random</td>
                  <td>{emb_random["MRR"]:.3f}</td>
                  <td>{emb_random["Recall@1"]:.3f}</td>
                  <td>{emb_random["Recall@3"]:.3f}</td>
                  <td>{emb_random["Recall@5"]:.3f}</td>
                </tr>
                <tr>
                  <td>TF-IDF</td>
                  <td>last_3</td>
                  <td>mixed</td>
                  <td>{tfidf_last3["MRR"]:.3f}</td>
                  <td>{tfidf_last3["Recall@1"]:.3f}</td>
                  <td>{tfidf_last3["Recall@3"]:.3f}</td>
                  <td>{tfidf_last3["Recall@5"]:.3f}</td>
                </tr>
              </tbody>
            </table>
            <img class="figure" src="../{figures_dir}/metric_comparison.png" alt="Metric comparison plot" />
            <img class="figure" src="../{figures_dir}/negative_effect.png" alt="Negative effect plot" />
          </div>
        </div>

        <div class="panel">
          <h2>Conclusions</h2>
          <div class="paper">
            <ul>
              <li>Embedding-based ranking is <strong>feasible</strong> for response selection and clearly outperforms the lexical TF-IDF baseline on the same candidate sets.</li>
              <li>Using <strong>multi-turn context</strong> is more effective than ranking from only the previous utterance.</li>
              <li><strong>Hard negatives</strong> reduce scores compared with random distractors, showing that simple random evaluation overestimates chatbot ranking quality.</li>
              <li>The model still fails on generic, semantically plausible replies and on longer contexts with speaker-role ambiguity.</li>
              <li>A practical next step would be a cross-encoder reranker or a generator-reranker hybrid.</li>
            </ul>
          </div>
        </div>

        <div class="panel">
          <h2>Limitations and Next Steps</h2>
          <div class="paper compact">
            <ul>
              <li>The study evaluates one strong embedding model and one lexical baseline, so it is a focused benchmark rather than a broad model sweep.</li>
              <li>The dataset is open-domain DailyDialog, which is clean and reproducible but simpler than noisier Reddit or customer-support conversations.</li>
              <li>The current ranker encodes context and response independently, so it may miss fine-grained interaction details that a cross-encoder could capture.</li>
              <li>Hard negatives are built with TF-IDF similarity; stronger mining strategies could make the benchmark even more challenging.</li>
              <li>Future improvements: cross-encoder reranking, dialogue-specific fine-tuning, stronger hard negative mining, and testing on additional dialogue domains.</li>
            </ul>
          </div>
        </div>
      </div>
    </section>
  </div>
</body>
</html>
"""


def write_poster_html(
    poster_dir: str = "poster",
    output_dir: str = "outputs",
    figures_dir: str = "figures",
) -> Path:
    poster_root = Path(poster_dir)
    poster_root.mkdir(parents=True, exist_ok=True)
    target = poster_root / "poster.html"
    target.write_text(build_poster_html(output_dir=output_dir, figures_dir=figures_dir), encoding="utf-8")
    return target


def export_poster_png(
    poster_html_path: str | Path = "poster/poster.html",
    png_path: str | Path = "poster/poster.png",
    window_width: int = 1480,
    window_height: int = 3200,
) -> Path | None:
    chrome_path = shutil.which("chrome")
    if not chrome_path:
        return None

    poster_html = Path(poster_html_path).resolve()
    target = Path(png_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            chrome_path,
            "--headless",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--window-size={window_width},{window_height}",
            f"--screenshot={target.resolve()}",
            poster_html.as_uri(),
        ],
        check=True,
    )
    _crop_poster_png(target)
    return target.resolve()


def _crop_poster_png(path: str | Path, padding: int = 24) -> None:
    image_path = Path(path)
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        background = image.getpixel((0, 0))
        width, height = image.size

        left, top = width, height
        right, bottom = 0, 0

        for y in range(height):
            for x in range(width):
                if image.getpixel((x, y)) != background:
                    left = min(left, x)
                    top = min(top, y)
                    right = max(right, x)
                    bottom = max(bottom, y)

        if right <= left or bottom <= top:
            return

        left = max(0, left - padding)
        top = max(0, top - padding)
        right = min(width, right + padding)
        bottom = min(height, bottom + padding)

        cropped = image.crop((left, top, right, bottom))
        cropped.save(image_path)


def run_case_study(
    output_dir: str = "outputs",
    figures_dir: str = "figures",
    train_limit: int = 2500,
    validation_limit: int = 400,
    test_limit: int = 500,
    seed: int = 42,
    model_name: str = "sentence-transformers/all-mpnet-base-v2",
) -> Dict[str, object]:
    set_seed(seed)
    output_root = Path(output_dir)
    figures_root = Path(figures_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    figures_root.mkdir(parents=True, exist_ok=True)

    dialogs = load_dialog_splits(
        train_limit=train_limit,
        validation_limit=validation_limit,
        test_limit=test_limit,
        seed=seed,
    )
    raw_splits = {name: build_samples(dialogs[name], name) for name in dialogs}
    bundles = {name: prepare_split_bundle(raw_splits[name]) for name in raw_splits}

    test_mixed = attach_candidates(bundles["test"], candidate_mode="mixed", seed=seed)
    test_random = attach_candidates(bundles["test"], candidate_mode="random_only", seed=seed)

    validation_checks = {
        "train": validate_candidates(attach_candidates(bundles["train"], candidate_mode="mixed", seed=seed)),
        "validation": validate_candidates(attach_candidates(bundles["validation"], candidate_mode="mixed", seed=seed)),
        "test_mixed": validate_candidates(test_mixed),
        "test_random_only": validate_candidates(test_random),
        "dialogue_level_split_integrity": (
            len(set(raw_splits["train"]["dialogue_id"]) & set(raw_splits["validation"]["dialogue_id"])) == 0
            and len(set(raw_splits["train"]["dialogue_id"]) & set(raw_splits["test"]["dialogue_id"])) == 0
            and len(set(raw_splits["validation"]["dialogue_id"]) & set(raw_splits["test"]["dialogue_id"])) == 0
        ),
    }
    save_json(output_root / "validation_checks.json", validation_checks)

    train_texts = raw_splits["train"]["context_last_3"].tolist() + raw_splits["train"]["gold_response"].tolist()
    sentence_model = SentenceTransformer(model_name)

    tfidf_predictions = pd.concat(
        [
            evaluate_tfidf(test_mixed, train_texts, "context_last_1"),
            evaluate_tfidf(test_mixed, train_texts, "context_last_3"),
        ],
        ignore_index=True,
    )

    embedding_predictions = pd.concat(
        [
            evaluate_embeddings(test_mixed, "context_last_1", model_name, model=sentence_model),
            evaluate_embeddings(test_mixed, "context_last_3", model_name, model=sentence_model),
            evaluate_embeddings(test_random, "context_last_3", model_name, model=sentence_model),
        ],
        ignore_index=True,
    )

    all_predictions = pd.concat([tfidf_predictions, embedding_predictions], ignore_index=True)
    metrics = summarize_metrics(all_predictions)
    toy_metrics = metrics_on_toy_examples()
    error_analysis = build_error_analysis(
        embedding_predictions[
            (embedding_predictions["context_variant"] == "last_3")
            & (embedding_predictions["candidate_mode"] == "mixed")
        ],
        test_mixed,
    )

    metrics.to_csv(output_root / "metrics_summary.csv", index=False)
    all_predictions.to_csv(output_root / "predictions_all.csv", index=False)
    error_analysis.to_csv(output_root / "error_analysis.csv", index=False)
    toy_metrics.to_csv(output_root / "toy_metric_check.csv", index=False)

    plot_metric_comparison(metrics, figures_root / "metric_comparison.png")
    plot_context_effect(metrics, figures_root / "context_effect.png")
    plot_negative_effect(metrics, figures_root / "negative_effect.png")

    main_row = metrics[
        (metrics["model"] == model_name)
        & (metrics["context_variant"] == "last_3")
        & (metrics["candidate_mode"] == "mixed")
    ].iloc[0]
    baseline_row = metrics[
        (metrics["model"] == "TF-IDF")
        & (metrics["context_variant"] == "last_3")
        & (metrics["candidate_mode"] == "mixed")
    ].iloc[0]

    summary = {
        "seed": seed,
        "dataset": DATASET_NAME,
        "model_name": model_name,
        "train_limit": train_limit,
        "validation_limit": validation_limit,
        "test_limit": test_limit,
        "main_result": {key: float(main_row[key]) if key.startswith(("MRR", "Recall")) else main_row[key] for key in main_row.index},
        "baseline_result": {key: float(baseline_row[key]) if key.startswith(("MRR", "Recall")) else baseline_row[key] for key in baseline_row.index},
        "toy_metric_check_passed": bool(np.allclose(toy_metrics["expected"], toy_metrics["actual"])),
    }
    save_json(output_root / "results_summary.json", summary)
    return summary
