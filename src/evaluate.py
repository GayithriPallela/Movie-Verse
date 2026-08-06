"""
Evaluation metrics for comparing recommenders head-to-head.

RMSE/MAE measure rating-prediction accuracy but say nothing about
whether the *top* recommendations are good. Precision@K, Recall@K, and
NDCG@K measure ranking quality, which is what a user actually
experiences (they see a top-10 list, not a predicted rating).
"""

import numpy as np
import pandas as pd


def precision_at_k(recommended_ids: list, relevant_ids: set, k: int = 10) -> float:
    """Fraction of the top-K recommendations that are actually relevant."""
    top_k = recommended_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for mid in top_k if mid in relevant_ids)
    return hits / len(top_k)


def recall_at_k(recommended_ids: list, relevant_ids: set, k: int = 10) -> float:
    """Fraction of all relevant items that were captured in the top-K."""
    if not relevant_ids:
        return 0.0
    top_k = recommended_ids[:k]
    hits = sum(1 for mid in top_k if mid in relevant_ids)
    return hits / len(relevant_ids)


def ndcg_at_k(recommended_ids: list, relevant_ids: set, k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain: rewards relevant items
    appearing higher in the ranked list, not just present anywhere in it."""
    top_k = recommended_ids[:k]
    dcg = sum(
        1.0 / np.log2(i + 2) for i, mid in enumerate(top_k) if mid in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_model(model_recommend_fn, test_ratings: pd.DataFrame,
                    relevance_threshold: float = 4.0, k: int = 10) -> dict:
    """
    Generic evaluation loop: for each user in test_ratings, get that
    model's top-K recommendations and compare against the movies the
    user actually rated >= relevance_threshold in the held-out test set.

    model_recommend_fn: function(user_id, top_n) -> list of movieIds
    """
    precisions, recalls, ndcgs = [], [], []

    for user_id, group in test_ratings.groupby("userId"):
        relevant = set(group[group["rating"] >= relevance_threshold]["movieId"])
        if not relevant:
            continue

        recommended = model_recommend_fn(user_id, k)

        precisions.append(precision_at_k(recommended, relevant, k))
        recalls.append(recall_at_k(recommended, relevant, k))
        ndcgs.append(ndcg_at_k(recommended, relevant, k))

    return {
        f"Precision@{k}": np.mean(precisions) if precisions else 0.0,
        f"Recall@{k}": np.mean(recalls) if recalls else 0.0,
        f"NDCG@{k}": np.mean(ndcgs) if ndcgs else 0.0,
        "n_users_evaluated": len(precisions),
    }


if __name__ == "__main__":
    print(
        "Import evaluate_model() and call it with each recommender's "
        "recommend function to compare Precision@K / Recall@K / NDCG@K "
        "across your popularity, content-based, collaborative, and "
        "hybrid models on the same held-out test split."
    )
