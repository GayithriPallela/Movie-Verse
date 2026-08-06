"""
Content-based recommender.

Builds a TF-IDF vector for each movie from its genres + user-supplied
tags, then recommends movies most similar (cosine similarity) to a
given movie or to a user's liked movies.
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from data_loader import load_data


class ContentBasedRecommender:
    def __init__(self, movies: pd.DataFrame, tags: pd.DataFrame):
        self.movies = movies.copy().reset_index(drop=True)
        self._build_feature_matrix(tags)

    def _build_feature_matrix(self, tags: pd.DataFrame) -> None:
        # genres come as "Action|Adventure|Sci-Fi" -> turn pipes into spaces
        genre_text = self.movies["genres"].fillna("").str.replace("|", " ", regex=False)

        # aggregate all tags per movie into one string
        tag_text = (
            tags.groupby("movieId")["tag"]
            .apply(lambda t: " ".join(t.astype(str)))
            .reindex(self.movies["movieId"])
            .fillna("")
            .reset_index(drop=True)
        )

        combined_text = genre_text + " " + tag_text

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(combined_text)

        self.movie_id_to_idx = {
            mid: idx for idx, mid in enumerate(self.movies["movieId"])
        }

    def similar_to_movie(self, movie_id: int, top_n: int = 10) -> pd.DataFrame:
        """Find movies most similar in content to a given movie."""
        if movie_id not in self.movie_id_to_idx:
            raise ValueError(f"movieId {movie_id} not found")

        idx = self.movie_id_to_idx[movie_id]
        sims = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).flatten()

        result = self.movies.copy()
        result["similarity"] = sims
        result = result[result["movieId"] != movie_id]
        return result.sort_values("similarity", ascending=False).head(top_n)[
            ["movieId", "title", "genres", "similarity"]
        ]

    def recommend_for_user(self, liked_movie_ids: list[int], top_n: int = 10) -> pd.DataFrame:
        """Average the TF-IDF vectors of a user's liked movies, then
        recommend the closest unseen movies to that average profile.
        This is the standard way to extend content-based filtering from
        'similar to one movie' to 'similar to a user's taste'."""
        idxs = [self.movie_id_to_idx[mid] for mid in liked_movie_ids if mid in self.movie_id_to_idx]
        if not idxs:
            raise ValueError("None of the liked movie IDs were found")

        user_profile = self.tfidf_matrix[idxs].mean(axis=0)
        # convert numpy matrix -> array for cosine_similarity
        import numpy as np
        user_profile = np.asarray(user_profile)

        sims = cosine_similarity(user_profile, self.tfidf_matrix).flatten()

        result = self.movies.copy()
        result["similarity"] = sims
        result = result[~result["movieId"].isin(liked_movie_ids)]
        return result.sort_values("similarity", ascending=False).head(top_n)[
            ["movieId", "title", "genres", "similarity"]
        ]


if __name__ == "__main__":
    data = load_data()
    rec = ContentBasedRecommender(data["movies"], data["tags"])

    # Toy Story (1995) is movieId 1 in MovieLens
    print("Movies similar to Toy Story (1995):")
    print(rec.similar_to_movie(1))
