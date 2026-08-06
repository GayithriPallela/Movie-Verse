"""
Popularity baseline recommender.

This is the model every other approach in this project needs to beat.
Two flavors are included:
    - Highest average rating (with a minimum ratings-count threshold,
      to avoid a movie with one 5-star rating topping the list)
    - Most-rated (pure popularity, ignores rating value)
"""

import pandas as pd
from data_loader import load_data


def top_by_average_rating(ratings: pd.DataFrame, movies: pd.DataFrame,
                           min_ratings: int = 50, top_n: int = 10) -> pd.DataFrame:
    """Recommend movies with the highest average rating, filtered to
    movies with at least `min_ratings` ratings so obscure one-off
    ratings don't dominate the list."""
    stats = ratings.groupby("movieId")["rating"].agg(["mean", "count"])
    stats = stats[stats["count"] >= min_ratings]
    stats = stats.sort_values("mean", ascending=False).head(top_n)

    result = stats.join(movies.set_index("movieId"), on="movieId")
    return result[["title", "mean", "count"]].rename(
        columns={"mean": "avg_rating", "count": "num_ratings"}
    )


def top_by_popularity(ratings: pd.DataFrame, movies: pd.DataFrame,
                       top_n: int = 10) -> pd.DataFrame:
    """Recommend the most-rated movies, regardless of rating value."""
    counts = ratings.groupby("movieId").size().sort_values(ascending=False).head(top_n)
    result = counts.to_frame("num_ratings").join(movies.set_index("movieId"), on="movieId")
    return result[["title", "num_ratings"]]


def recommend_for_new_user(ratings: pd.DataFrame, movies: pd.DataFrame,
                            top_n: int = 10) -> pd.DataFrame:
    """The cold-start answer: for a user with zero history, popularity
    is the only sane recommendation. This is also useful as a fallback
    inside the hybrid model."""
    return top_by_average_rating(ratings, movies, min_ratings=100, top_n=top_n)


if __name__ == "__main__":
    data = load_data()
    ratings, movies = data["ratings"], data["movies"]

    print("Top by average rating (min 50 ratings):")
    print(top_by_average_rating(ratings, movies))

    print("\nTop by popularity (most rated):")
    print(top_by_popularity(ratings, movies))
