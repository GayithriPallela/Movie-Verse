"""
Run all recommenders on the same held-out test split and compare them
on Precision@K, Recall@K, and NDCG@K.

Usage:
    python src/run_evaluation.py
"""

import pandas as pd
from sklearn.model_selection import train_test_split as sk_split

from data_loader import load_data
from popularity_baseline import top_by_average_rating
from content_based import ContentBasedRecommender
from collaborative import CollaborativeRecommender
from evaluate import evaluate_model

K = 10
RELEVANCE_THRESHOLD = 4.0


def main():
    data = load_data()
    ratings, movies, tags = data["ratings"], data["movies"], data["tags"]

    # Split once, shared across all models so the comparison is fair
    train_ratings, test_ratings = sk_split(ratings, test_size=0.2, random_state=42)

    print(f"Train ratings: {len(train_ratings):,} | Test ratings: {len(test_ratings):,}\n")

    results = {}

    # --- Popularity baseline ---
    popular_ids = top_by_average_rating(
        train_ratings, movies, min_ratings=50, top_n=K * 3
    ).index.tolist()

    def popularity_recommend(user_id, k):
        seen = set(train_ratings[train_ratings["userId"] == user_id]["movieId"])
        return [mid for mid in popular_ids if mid not in seen][:k]

    results["Popularity"] = evaluate_model(popularity_recommend, test_ratings, RELEVANCE_THRESHOLD, K)

    # --- Content-based ---
    content_model = ContentBasedRecommender(movies, tags)

    def content_recommend(user_id, k):
        liked = train_ratings[
            (train_ratings["userId"] == user_id) & (train_ratings["rating"] >= RELEVANCE_THRESHOLD)
        ]["movieId"].tolist()
        if not liked:
            return []
        try:
            recs = content_model.recommend_for_user(liked, top_n=k)
            return recs["movieId"].tolist()
        except ValueError:
            return []

    results["Content-Based"] = evaluate_model(content_recommend, test_ratings, RELEVANCE_THRESHOLD, K)

    # --- Collaborative filtering ---
    collab_model = CollaborativeRecommender(train_ratings)
    collab_model.fit(test_size=0.001)

    def collab_recommend(user_id, k):
        try:
            recs = collab_model.recommend_for_user(user_id, movies, top_n=k)
            return recs["movieId"].tolist()
        except Exception:
            return []

    results["Collaborative"] = evaluate_model(collab_recommend, test_ratings, RELEVANCE_THRESHOLD, K)

    # --- Print comparison table ---
    df = pd.DataFrame(results).T
    print("=" * 60)
    print(f"MODEL COMPARISON (K={K}, relevance threshold={RELEVANCE_THRESHOLD})")
    print("=" * 60)
    print(df.round(4))
    print("\nHigher is better for all metrics.")


if __name__ == "__main__":
    main()