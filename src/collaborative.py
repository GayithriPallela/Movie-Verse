"""
Collaborative filtering recommender via matrix factorization (SVD).

Uses the `surprise` library, which implements the same family of
algorithms that won the Netflix Prize. This ignores movie content
entirely and only learns from the patterns in the user-item rating
matrix.
"""

import pandas as pd
from surprise import SVD, Dataset, Reader
from surprise.model_selection import train_test_split
from surprise import accuracy
from data_loader import load_data


class CollaborativeRecommender:
    def __init__(self, ratings: pd.DataFrame, n_factors: int = 50, n_epochs: int = 20):
        reader = Reader(rating_scale=(ratings["rating"].min(), ratings["rating"].max()))
        self.dataset = Dataset.load_from_df(ratings[["userId", "movieId", "rating"]], reader)
        self.model = SVD(n_factors=n_factors, n_epochs=n_epochs, random_state=42)
        self.ratings = ratings

    def fit(self, test_size: float = 0.2):
        """Train on a train split, return the held-out test set for evaluation."""
        trainset, testset = train_test_split(self.dataset, test_size=test_size, random_state=42)
        self.model.fit(trainset)
        self.trainset = trainset
        return testset

    def evaluate_rmse(self, testset) -> float:
        predictions = self.model.test(testset)
        return accuracy.rmse(predictions, verbose=False)

    def recommend_for_user(self, user_id: int, movies: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
        """Predict ratings for every movie the user hasn't rated yet,
        return the top N by predicted rating."""
        rated_movie_ids = set(self.ratings[self.ratings["userId"] == user_id]["movieId"])
        all_movie_ids = set(movies["movieId"])
        unrated = all_movie_ids - rated_movie_ids

        predictions = [
            (mid, self.model.predict(user_id, mid).est) for mid in unrated
        ]
        predictions.sort(key=lambda x: x[1], reverse=True)
        top = predictions[:top_n]

        result = pd.DataFrame(top, columns=["movieId", "predicted_rating"])
        return result.merge(movies[["movieId", "title", "genres"]], on="movieId")


if __name__ == "__main__":
    data = load_data()
    ratings, movies = data["ratings"], data["movies"]

    rec = CollaborativeRecommender(ratings)
    testset = rec.fit()
    print(f"RMSE on held-out test set: {rec.evaluate_rmse(testset):.4f}")

    sample_user = ratings["userId"].iloc[0]
    print(f"\nTop recommendations for user {sample_user}:")
    print(rec.recommend_for_user(sample_user, movies))
