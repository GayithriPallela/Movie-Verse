"""
Interactive demo of the movie recommender.

Run with:
    streamlit run app/streamlit_app.py
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import streamlit as st
from data_loader import load_data
from content_based import ContentBasedRecommender

st.set_page_config(page_title="Movie Recommender", layout="centered")
st.title("🎬 Movie Recommender")
st.caption("Content-based recommendations powered by TF-IDF over genres + tags, built on MovieLens.")


@st.cache_resource
def get_recommender():
    data = load_data()
    return data, ContentBasedRecommender(data["movies"], data["tags"])


data, rec = get_recommender()
movies = data["movies"]

movie_title = st.selectbox(
    "Pick a movie you like:",
    options=movies["title"].sort_values().tolist(),
)

top_n = st.slider("How many recommendations?", min_value=5, max_value=20, value=10)

if st.button("Recommend"):
    movie_id = movies[movies["title"] == movie_title]["movieId"].iloc[0]
    results = rec.similar_to_movie(movie_id, top_n=top_n)

    st.subheader(f"Because you liked *{movie_title}*:")
    for _, row in results.iterrows():
        st.write(f"**{row['title']}** — {row['genres']}  \nsimilarity: {row['similarity']:.3f}")

st.divider()
st.caption(
    "This demo uses the content-based model for simplicity. The full project "
    "also includes a collaborative-filtering model (src/collaborative.py) and "
    "a hybrid blend (src/hybrid.py) — swap in HybridRecommender here once "
    "you've got user IDs to work with instead of a single liked movie."
)
