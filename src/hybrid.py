"""
Hybrid recommender: blends content-based and collaborative filtering.

Why: collaborative filtering alone can't recommend anything for a user
or movie with no ratings yet (cold start). Content-based alone tends to
over-recommend near-duplicates. Blending the two scores gets the
strengths of both.
"""

import pandas as pd
from data_loader import load_data
from content_based import ContentBasedRecommender
from collaborative import CollaborativeRecommender


class HybridRecommender:
    def __init__(self, movies: pd.DataFrame, tags: pd.DataFrame, ratings: pd.DataFrame,
                 content_weight: float = 0.4, collab_weight: float = 0.6):
        self.movies = movies
        self.ratings = ratings
        self.content_weight = content_weight
        self.collab_weight = collab_weight

        self.content_model = ContentBasedRecommender(movies, tags)
        self.collab_model = CollaborativeRecommender(ratings)
        self.collab_model.fit()

    def recommend_for_user(self, user_id: int, top_n: int = 10) -> pd.DataFrame:
        user_ratings = self.ratings[self.ratings["userId"] == user_id]

        # cold-start user: fall back to content model isn't possible either
        # without at least one liked movie, so fall back to popularity
        if user_ratings.empty:
            from popularity_baseline import recommend_for_new_user
            return recommend_for_new_user(self.ratings, self.movies, top_n)

        liked_movie_ids = user_ratings[user_ratings["rating"] >= 4.0]["movieId"].tolist()

        # collaborative score for every unrated movie
        collab_scores = self.collab_model.recommend_for_user(
            user_id, self.movies, top_n=200  # wide net, re-ranked below
        ).set_index("movieId")["predicted_rating"]

        # normalize collaborative scores to 0-1 to match cosine similarity range
        collab_norm = (collab_scores - collab_scores.min()) / (collab_scores.max() - collab_scores.min())

        if liked_movie_ids:
            content_scores = self.content_model.recommend_for_user(
                liked_movie_ids, top_n=200
            ).set_index("movieId")["similarity"]
        else:
            content_scores = pd.Series(dtype=float)

        blended = pd.DataFrame({"collab": collab_norm}).join(
            content_scores.rename("content"), how="outer"
        ).fillna(0)

        blended["score"] = (
            self.collab_weight * blended["collab"] + self.content_weight * blended["content"]
        )
        blended = blended.sort_values("score", ascending=False).head(top_n)

        return blended.join(self.movies.set_index("movieId"))[["title", "genres", "score"]]


if __name__ == "__main__":
    data = load_data()
    hybrid = HybridRecommender(data["movies"], data["tags"], data["ratings"])

    sample_user = data["ratings"]["userId"].iloc[0]
    print(f"Hybrid recommendations for user {sample_user}:")
    print(hybrid.recommend_for_user(sample_user))
