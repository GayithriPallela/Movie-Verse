"""
Download and load the MovieLens ml-latest-small dataset.

Usage:
    python src/data_loader.py          # downloads data/ if missing
    from data_loader import load_data  # use in other scripts/notebooks
"""

import os
import zipfile
import requests
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
ZIP_PATH = os.path.join(DATA_DIR, "ml-latest-small.zip")
EXTRACT_DIR = os.path.join(DATA_DIR, "ml-latest-small")


def download_dataset(force: bool = False) -> None:
    """Download and unzip MovieLens ml-latest-small if not already present."""
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(EXTRACT_DIR) and not force:
        print(f"Dataset already present at {EXTRACT_DIR}")
        return

    print(f"Downloading {DATASET_URL} ...")
    resp = requests.get(DATASET_URL, timeout=60)
    resp.raise_for_status()
    with open(ZIP_PATH, "wb") as f:
        f.write(resp.content)

    print("Extracting...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(DATA_DIR)

    os.remove(ZIP_PATH)
    print(f"Done. Data at {EXTRACT_DIR}")


def load_data():
    """
    Load MovieLens CSVs into DataFrames.

    Returns:
        dict with keys: 'ratings', 'movies', 'tags', 'links'
    """
    if not os.path.exists(EXTRACT_DIR):
        download_dataset()

    ratings = pd.read_csv(os.path.join(EXTRACT_DIR, "ratings.csv"))
    movies = pd.read_csv(os.path.join(EXTRACT_DIR, "movies.csv"))
    tags = pd.read_csv(os.path.join(EXTRACT_DIR, "tags.csv"))
    links = pd.read_csv(os.path.join(EXTRACT_DIR, "links.csv"))

    return {"ratings": ratings, "movies": movies, "tags": tags, "links": links}


def summarize(data: dict) -> None:
    """Print quick EDA stats — sparsity, rating distribution, etc."""
    ratings = data["ratings"]
    movies = data["movies"]

    n_users = ratings["userId"].nunique()
    n_movies = movies["movieId"].nunique()
    n_ratings = len(ratings)
    sparsity = 1 - (n_ratings / (n_users * n_movies))

    print(f"Users:        {n_users:,}")
    print(f"Movies:       {n_movies:,}")
    print(f"Ratings:      {n_ratings:,}")
    print(f"Sparsity:     {sparsity:.4%}  (fraction of user-movie pairs with NO rating)")
    print(f"Rating range: {ratings['rating'].min()} - {ratings['rating'].max()}")
    print("\nRating distribution:")
    print(ratings["rating"].value_counts().sort_index())


if __name__ == "__main__":
    download_dataset()
    data = load_data()
    summarize(data)
