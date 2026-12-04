"""Content-based movie recommender: the pure logic behind the CineMatch app.

Nothing here imports Streamlit, touches the network or reads module-level state, so it
can be tested directly. ``app.py`` handles the UI, caching and poster fetching.

How it works: each movie becomes a "tags" string (genres, keywords, top-3 cast and the
director), the tags are vectorised with TF-IDF, and movies are ranked by cosine
similarity to the one the user picked.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

MOVIES_CSV = "tmdb_5000_movies.csv"
CREDITS_CSV = "tmdb_5000_credits.csv"
ALL_GENRES = "All Genres"


def normalize_id(value) -> str | None:
    """Convert numeric or string movie IDs into a clean integer string."""
    try:
        return str(int(float(value)))
    except (TypeError, ValueError, OverflowError):
        return None


def parse_names(raw_value, limit: int | None = None, job: str | None = None) -> list[str]:
    """Extract name strings from a serialized TMDB list column.

    ``limit`` keeps only the first N entries (used for cast); ``job`` keeps only entries
    with that job (used to pick the director out of the crew). Bad input gives ``[]``.
    """
    if not isinstance(raw_value, str) or not raw_value.strip():
        return []
    try:
        items = ast.literal_eval(raw_value)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(items, list):
        return []
    if job is not None:
        items = [x for x in items if isinstance(x, dict) and x.get("job") == job]
    elif limit is not None:
        items = items[:limit]
    return [x["name"] for x in items if isinstance(x, dict) and x.get("name")]


def parse_genre_names(raw_value) -> list[str]:
    """Extract genre names from the JSON ``genres`` column of the movies CSV."""
    try:
        raw_genres = json.loads(raw_value) if isinstance(raw_value, str) else []
    except (json.JSONDecodeError, TypeError):
        return []
    return [g["name"] for g in raw_genres if isinstance(g, dict) and g.get("name")]


def build_model(movies_raw: pd.DataFrame, credits_raw: pd.DataFrame):
    """Build the movie table and cosine-similarity matrix from the two TMDB tables."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    merged = movies_raw.merge(credits_raw, on="title")
    merged = merged[["movie_id", "title", "overview", "genres", "keywords", "cast", "crew"]].copy()

    tags = [
        " ".join(g + k + c + d).lower()
        for g, k, c, d in zip(
            merged["genres"].apply(parse_names),
            merged["keywords"].apply(parse_names),
            merged["cast"].apply(lambda v: parse_names(v, limit=3)),
            merged["crew"].apply(lambda v: parse_names(v, job="Director")),
            strict=True,
        )
    ]
    movies_df = merged[["movie_id", "title", "overview"]].copy()
    movies_df["tags"] = tags

    tfidf_matrix = TfidfVectorizer(stop_words="english").fit_transform(movies_df["tags"]).astype(np.float32)
    return movies_df.reset_index(drop=True), cosine_similarity(tfidf_matrix, tfidf_matrix)


def build_model_from_csv(root: Path):
    """Read the TMDB CSV files from ``root`` and build the model."""
    movies_csv = Path(root) / MOVIES_CSV
    credits_csv = Path(root) / CREDITS_CSV
    if not movies_csv.exists() or not credits_csv.exists():
        raise FileNotFoundError("Missing movie_data.pkl and TMDB CSV files.")
    return build_model(pd.read_csv(movies_csv), pd.read_csv(credits_csv))


def rank_similar(similarity_row, selected_position: int, limit: int, allowed_positions=None):
    """Return up to ``limit`` ``(position, score)`` pairs, most similar first.

    The selected movie is never included. ``allowed_positions`` (a set of row positions)
    restricts the candidates, which is how the genre filter is applied.
    """
    scores = [
        (pos, float(score))
        for pos, score in enumerate(similarity_row)
        if pos != selected_position and (allowed_positions is None or pos in allowed_positions)
    ]
    scores.sort(key=lambda item: item[1], reverse=True)
    return scores[:limit]


def safe_float(value) -> float:
    """Convert to float, treating missing or non-numeric values as 0.0."""
    if value is None or pd.isna(value):
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
