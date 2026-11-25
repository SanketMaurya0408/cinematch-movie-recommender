import ast
import concurrent.futures
import html
import json
import os
import pickle
import re
import unicodedata
import urllib.parse
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageOps


# ==========================================
# 1. PAGE CONFIGURATION & THEME STYLING
# ==========================================

st.set_page_config(
    page_title="CineMatch | Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).resolve().parent


def inject_custom_styles():
    """Apply clean, modern website styling and hide the unused sidebar."""
    st.markdown(
        """
        <style>
        /* Hide sidebar and Streamlit deploy/decoration chrome for a clean website feel */
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        [data-testid="stAppDeployButton"],
        [data-testid="stDecoration"] {
            display: none !important;
        }

        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 2.25rem !important;
        }

        /* Centered modern web-app container */
        .block-container {
            max-width: 1240px;
            padding-top: 1.1rem;
            padding-bottom: 3rem;
        }

        /* Hero navbar header */
        .site-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
            border-radius: 16px;
            background: linear-gradient(135deg, #111827 0%, #1e293b 65%, #311022 100%);
            border: 1px solid rgba(255, 255, 255, 0.10);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
        }

        .site-brand {
            display: flex;
            align-items: center;
            gap: 0.9rem;
        }

        .brand-mark {
            width: 46px;
            height: 46px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(135deg, #e11d48, #f97316);
            font-size: 1.45rem;
            box-shadow: 0 6px 16px rgba(225, 29, 72, 0.35);
            flex-shrink: 0;
        }

        .brand-title {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #f8fafc;
            line-height: 1.2;
        }

        .brand-subtitle {
            margin: 0.2rem 0 0 0;
            font-size: 0.92rem;
            color: #cbd5e1;
        }

        .header-stat {
            padding: 0.45rem 0.9rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.14);
            color: #e2e8f0;
            font-size: 0.84rem;
            font-weight: 600;
            white-space: nowrap;
        }

        /* Poster artwork cards and real poster images */
        [data-testid="stImage"] img {
            border-radius: 12px;
            aspect-ratio: 20 / 29;
            object-fit: cover;
            border: 1px solid rgba(255, 255, 255, 0.14);
            box-shadow: 0 10px 24px rgba(0, 0, 0, 0.28);
        }

        .poster-card {
            position: relative;
            width: 100%;
            aspect-ratio: 20 / 29;
            border-radius: 12px;
            padding: 1rem;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            color: #f8fafc;
            border: 1px solid rgba(255, 255, 255, 0.12);
            overflow: hidden;
            box-sizing: border-box;
        }

        .poster-card--hero {
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.32);
        }

        .poster-card--grid {
            margin-bottom: 0.35rem;
        }

        .poster-top-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.78rem;
            font-weight: 600;
        }

        .poster-badge {
            padding: 0.22rem 0.55rem;
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(255, 255, 255, 0.16);
            color: #f8fafc;
            backdrop-filter: blur(4px);
        }

        .poster-badge--rating {
            color: #fbbf24;
        }

        .poster-badge--match {
            background: rgba(225, 29, 72, 0.88);
            border-color: rgba(255, 255, 255, 0.2);
        }

        .poster-center-mark {
            font-size: 2.5rem;
            font-weight: 800;
            letter-spacing: -0.04em;
            color: rgba(255, 255, 255, 0.18);
            user-select: none;
            margin: 0.5rem 0;
        }

        .poster-card--hero .poster-center-mark {
            font-size: 3.4rem;
        }

        .poster-bottom-title {
            font-size: 0.98rem;
            font-weight: 700;
            line-height: 1.25;
            color: #ffffff;
            text-shadow: 0 2px 8px rgba(0, 0, 0, 0.45);
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
        }

        .poster-bottom-genre {
            margin-top: 0.25rem;
            font-size: 0.76rem;
            color: rgba(226, 232, 240, 0.85);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        /* Hero detail typography & badges */
        .hero-title {
            margin: 0;
            font-size: 1.95rem;
            font-weight: 700;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }

        .hero-tagline {
            margin: 0.35rem 0 0.75rem 0;
            font-style: italic;
            color: #94a3b8;
            font-size: 0.98rem;
        }

        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin: 0.5rem 0 0.9rem 0;
        }

        .genre-pill {
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(225, 29, 72, 0.14);
            color: #fda4af;
            border: 1px solid rgba(225, 29, 72, 0.32);
        }

        .meta-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
            margin: 0.75rem 0 1rem 0;
        }

        .meta-chip {
            padding: 0.35rem 0.75rem;
            border-radius: 8px;
            background: rgba(148, 163, 184, 0.10);
            border: 1px solid rgba(148, 163, 184, 0.18);
            font-size: 0.84rem;
            color: #e2e8f0;
        }

        .hero-overview {
            color: #cbd5e1;
            font-size: 0.96rem;
            line-height: 1.6;
            margin-bottom: 1rem;
        }

        /* Card text styling */
        .rec-title {
            font-size: 1.0rem;
            font-weight: 700;
            line-height: 1.3;
            height: 2.6rem;
            margin-bottom: 0.25rem;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
        }

        .rec-genres {
            font-size: 0.8rem;
            color: #94a3b8;
            min-height: 1.25rem;
            margin-bottom: 0.55rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .section-bar {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.75rem;
            margin: 1.25rem 0 0.75rem 0;
        }

        .section-heading {
            margin: 0;
            font-size: 1.35rem;
            font-weight: 700;
        }

        .section-subtext {
            font-size: 0.88rem;
            color: #94a3b8;
        }

        .site-footer {
            margin-top: 2.5rem;
            padding-top: 1rem;
            border-top: 1px solid rgba(148, 163, 184, 0.16);
            text-align: center;
            font-size: 0.84rem;
            color: #94a3b8;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_custom_styles()


# ==========================================
# 2. DATA LOADING & METADATA HELPERS
# ==========================================

def normalize_id(value):
    """Normalize movie IDs read from pandas or CSV files."""
    try:
        return str(int(float(value)))
    except (TypeError, ValueError, OverflowError):
        return None


def _find_data_file(filename):
    """Locate a dataset file in the project root or neighboring folder."""
    candidates = [
        ROOT / filename,
        ROOT / "Movie Recommendation System" / filename,
        ROOT.parent / "Movie Recommendation System" / filename,
    ]
    return next((path for path in candidates if path.exists()), None)


def _parse_json_names(raw_value, limit=None, required_job=None):
    """Extract name strings from stringified TMDB JSON/literal list columns."""
    if not isinstance(raw_value, str) or not raw_value.strip():
        return []
    try:
        items = ast.literal_eval(raw_value)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(items, list):
        return []

    if required_job is not None:
        items = [
            item
            for item in items
            if isinstance(item, dict) and item.get("job") == required_job
        ]
    elif limit is not None:
        items = items[:limit]

    return [
        item["name"]
        for item in items
        if isinstance(item, dict) and item.get("name")
    ]


def build_model_from_csv():
    """Build the movie DataFrame and TF-IDF similarity matrix from raw CSVs."""
    movies_csv = _find_data_file("tmdb_5000_movies.csv")
    credits_csv = _find_data_file("tmdb_5000_credits.csv")

    if movies_csv is None or credits_csv is None:
        raise FileNotFoundError(
            "Neither movie_data.pkl nor both TMDB CSV files "
            "(tmdb_5000_movies.csv, tmdb_5000_credits.csv) were found."
        )

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    raw_movies = pd.read_csv(movies_csv)
    raw_credits = pd.read_csv(credits_csv)
    merged = raw_movies.merge(raw_credits, on="title")
    merged = merged[
        ["movie_id", "title", "overview", "genres", "keywords", "cast", "crew"]
    ].copy()

    genres_col = merged["genres"].apply(_parse_json_names)
    keywords_col = merged["keywords"].apply(_parse_json_names)
    cast_col = merged["cast"].apply(lambda val: _parse_json_names(val, limit=3))
    crew_col = merged["crew"].apply(
        lambda val: _parse_json_names(val, required_job="Director")
    )

    merged["tags"] = [
        " ".join(g + k + c + d).lower()
        for g, k, c, d in zip(genres_col, keywords_col, cast_col, crew_col)
    ]
    movies_df = merged[["movie_id", "title", "overview", "tags"]].reset_index(
        drop=True
    )

    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(movies_df["tags"]).astype(np.float32)
    sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return movies_df, sim_matrix


@st.cache_resource(show_spinner="Loading recommendation engine...")
def load_movie_data():
    """Load the trained pickle model or fall back to building from CSV files."""
    file_path = ROOT / "movie_data.pkl"

    if file_path.exists():
        try:
            with open(file_path, "rb") as file:
                movies_df, sim_matrix = pickle.load(file)

            required_columns = {"movie_id", "title", "overview", "tags"}
            missing_columns = required_columns - set(movies_df.columns)
            if not missing_columns and len(movies_df) == len(sim_matrix):
                return movies_df.reset_index(drop=True), sim_matrix
        except (
            OSError,
            EOFError,
            ValueError,
            AttributeError,
            ModuleNotFoundError,
            pickle.UnpicklingError,
        ):
            pass

    return build_model_from_csv()


@st.cache_data
def load_movie_metadata():
    """Load optional TMDB movie metadata for genres, ratings, and release details."""
    csv_path = _find_data_file("tmdb_5000_movies.csv")
    if csv_path is None:
        return {}

    try:
        df = pd.read_csv(csv_path)
        if "id" in df.columns:
            id_column = "id"
        elif "movie_id" in df.columns:
            id_column = "movie_id"
        else:
            return {}

        metadata_map = {}
        for _, row in df.iterrows():
            movie_id = normalize_id(row[id_column])
            if movie_id is None:
                continue

            info = row.to_dict()
            raw_genres = info.get("genres", [])
            if isinstance(raw_genres, str):
                try:
                    raw_genres = json.loads(raw_genres)
                except (json.JSONDecodeError, TypeError):
                    raw_genres = []

            genres = []
            if isinstance(raw_genres, list):
                genres = [
                    item["name"]
                    for item in raw_genres
                    if isinstance(item, dict) and item.get("name")
                ]

            info["_genres"] = genres
            metadata_map[movie_id] = info

        return metadata_map
    except (OSError, ValueError, pd.errors.ParserError):
        return {}


POSTER_CACHE_DIR = ROOT / "poster_cache"
POSTER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
POSTER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}
_POSTER_MISS_CACHE = set()


def _normalize_title_text(title):
    """Normalize a title to lowercase ASCII words for matching."""
    ascii_text = (
        unicodedata.normalize("NFKD", str(title))
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    return re.sub(r"[^a-z0-9]+", " ", ascii_text.lower()).strip()


def _build_imdb_suggestion_url(title):
    """Build IMDb public suggestion JSON URL for a movie title."""
    slug = _normalize_title_text(title).replace(" ", "_")
    if not slug:
        return None
    bucket = slug[0] if slug[0].isalnum() else "x"
    return (
        f"https://v3.sg.media-imdb.com/suggestion/"
        f"{bucket}/{urllib.parse.quote(slug)}.json"
    )


def _select_imdb_poster_url(items, target_title, target_year):
    """Pick the best matching movie poster URL from IMDb suggestion results."""
    target_norm = _normalize_title_text(target_title)
    target_words = set(target_norm.split())
    valid_kinds = {"feature", "tv movie", "video", "tv special", "short"}

    scored = []
    for item in items:
        if not isinstance(item, dict):
            continue
        image_url = (item.get("i") or {}).get("imageUrl")
        if not image_url:
            continue

        kind = str(item.get("q") or "").lower()
        if kind and kind not in valid_kinds:
            continue

        item_title = str(item.get("l") or "")
        item_norm = _normalize_title_text(item_title)
        if not item_norm:
            continue

        exact_title = item_norm == target_norm
        item_words = set(item_norm.split())
        overlap = (
            len(target_words & item_words) / max(1, len(target_words | item_words))
            if target_words and item_words
            else 0.0
        )

        year_diff = None
        if target_year and str(target_year).isdigit() and item.get("y"):
            try:
                year_diff = abs(int(item["y"]) - int(target_year))
            except (TypeError, ValueError):
                year_diff = None

        # Require either a strong title match or exact title match.
        if not exact_title and overlap < 0.6:
            continue
        if year_diff is not None and year_diff > 2 and not exact_title:
            continue

        score = (
            (100 if exact_title else int(overlap * 60))
            + (30 if year_diff == 0 else (15 if year_diff == 1 else 0))
            + (5 if kind == "feature" else 0)
        )
        scored.append((score, image_url))

    if not scored:
        return None

    scored.sort(key=lambda pair: pair[0], reverse=True)
    best_url = scored[0][1]
    if "._V1_." in best_url:
        best_url = best_url.replace("._V1_.", "._V1_UX500_.")
    return best_url


def _download_and_cache_poster(movie_id, title, year, poster_path=None):
    """Fetch a poster image if needed, resize to 20:29, and cache on disk."""
    key = normalize_id(movie_id)
    if key is None:
        return None

    cache_path = POSTER_CACHE_DIR / f"{key}.jpg"
    if cache_path.exists():
        return str(cache_path)

    if key in _POSTER_MISS_CACHE:
        return None

    candidate_urls = []
    if isinstance(poster_path, str) and poster_path.startswith("/"):
        candidate_urls.append(f"https://image.tmdb.org/t/p/w500{poster_path}")

    sug_url = _build_imdb_suggestion_url(title)
    if sug_url:
        try:
            sug_resp = requests.get(sug_url, headers=POSTER_HEADERS, timeout=4)
            if sug_resp.status_code == 200:
                items = sug_resp.json().get("d", [])
                imdb_img = _select_imdb_poster_url(items, title, year)
                if imdb_img:
                    candidate_urls.append(imdb_img)
        except (requests.RequestException, ValueError):
            pass

    for url in candidate_urls:
        try:
            img_resp = requests.get(url, headers=POSTER_HEADERS, timeout=5)
            img_resp.raise_for_status()
            if not img_resp.headers.get("Content-Type", "").startswith("image/"):
                continue

            image = Image.open(BytesIO(img_resp.content)).convert("RGB")
            fitted = ImageOps.fit(
                image,
                (400, 580),
                method=Image.Resampling.LANCZOS,
            )
            tmp_path = POSTER_CACHE_DIR / f"{key}.{os.getpid()}.tmp.jpg"
            fitted.save(tmp_path, format="JPEG", quality=88)
            os.replace(tmp_path, cache_path)
            return str(cache_path)
        except (requests.RequestException, OSError, ValueError):
            continue

    _POSTER_MISS_CACHE.add(key)
    return None


def prefetch_posters(movie_items):
    """Fetch uncached posters concurrently for a list of (movie_id, title, info) items."""
    tasks = []
    for movie_id, title, info in movie_items:
        key = normalize_id(movie_id)
        if key is None:
            continue
        cache_path = POSTER_CACHE_DIR / f"{key}.jpg"
        if cache_path.exists() or key in _POSTER_MISS_CACHE:
            continue
        year = format_release_year(info.get("release_date"))
        tasks.append((key, title, year, info.get("poster_path")))

    if not tasks:
        return

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [
            executor.submit(_download_and_cache_poster, key, title, year, path)
            for key, title, year, path in tasks
        ]
        concurrent.futures.wait(futures, timeout=10)


try:
    movies, cosine_sim = load_movie_data()
except Exception as error:
    st.error(f"Could not load the movie model: {error}")
    st.stop()

if movies.empty:
    st.error("Your dataset contains no movies.")
    st.stop()

metadata = load_movie_metadata()


def get_movie_metadata(movie_id):
    """Return metadata dictionary for a movie ID."""
    key = normalize_id(movie_id)
    return metadata.get(key, {}) if key is not None else {}


def get_movie_genres(movie_id):
    """Return list of genre strings for a movie ID."""
    return get_movie_metadata(movie_id).get("_genres", [])


def get_movie_overview(movie_row):
    """Return the movie overview from the main dataset or CSV metadata."""
    overview = movie_row.get("overview", "")
    if isinstance(overview, str) and overview.strip():
        return overview.strip()

    info = get_movie_metadata(movie_row.get("movie_id"))
    fallback = info.get("overview", "")
    return fallback.strip() if isinstance(fallback, str) else ""


def format_release_year(release_date):
    """Extract a 4-digit year string from a release date."""
    if pd.isna(release_date) or not release_date:
        return None
    text = str(release_date).strip()
    return text[:4] if len(text) >= 4 and text[:4].isdigit() else text


def format_rating(value):
    """Format a numeric TMDB rating safely."""
    if pd.isna(value):
        return None
    try:
        return f"{float(value):.1f}"
    except (TypeError, ValueError):
        return None


def poster_gradient(title):
    """Pick a deterministic dark cinema gradient for a movie title."""
    palettes = [
        "linear-gradient(155deg, #1e1b4b 0%, #312e81 45%, #831843 100%)",
        "linear-gradient(155deg, #0f172a 0%, #1e3a5f 50%, #0f766e 100%)",
        "linear-gradient(155deg, #1f1627 0%, #581c87 50%, #be123c 100%)",
        "linear-gradient(155deg, #18181b 0%, #3f3f46 48%, #b45309 100%)",
        "linear-gradient(155deg, #0c192c 0%, #1d4ed8 48%, #0f172a 100%)",
        "linear-gradient(155deg, #1c1917 0%, #7f1d1d 52%, #1e293b 100%)",
    ]
    index = sum(ord(ch) for ch in str(title)) % len(palettes)
    return palettes[index]


def movie_monogram(title):
    """Create a 1-2 letter watermark monogram from a movie title."""
    words = [word for word in str(title).split() if word and word[0].isalnum()]
    if not words:
        return "🎬"
    if len(words) == 1:
        return words[0][:2].upper()
    return (words[0][0] + words[1][0]).upper()


def render_poster_card(movie_id, title, info, match_percent=None, hero=False):
    """Render either a fetched poster image or a styled cinema artwork card."""
    year = format_release_year(info.get("release_date"))
    cached_poster = _download_and_cache_poster(
        movie_id,
        title,
        year,
        info.get("poster_path"),
    )
    if cached_poster and Path(cached_poster).exists():
        st.image(cached_poster, width="stretch")
        return

    rating = format_rating(info.get("vote_average"))
    genres = info.get("_genres", [])
    genre_label = " · ".join(genres[:2]) if genres else "Feature Film"

    left_badge = (
        f'<span class="poster-badge poster-badge--match">{match_percent:.0f}% Match</span>'
        if match_percent is not None
        else (
            f'<span class="poster-badge">{html.escape(year)}</span>'
            if year
            else '<span class="poster-badge">Film</span>'
        )
    )
    right_badge = (
        f'<span class="poster-badge poster-badge--rating">★ {html.escape(rating)}</span>'
        if rating
        else (
            f'<span class="poster-badge">{html.escape(year)}</span>'
            if year and match_percent is not None
            else ""
        )
    )

    variant_class = "poster-card--hero" if hero else "poster-card--grid"
    gradient = poster_gradient(title)
    monogram = html.escape(movie_monogram(title))
    safe_title = html.escape(str(title))
    safe_genre = html.escape(genre_label)

    st.markdown(
        f"""
        <div class="poster-card {variant_class}" style="background: {gradient};">
            <div class="poster-top-row">
                <div>{left_badge}</div>
                <div>{right_badge}</div>
            </div>
            <div class="poster-center-mark">{monogram}</div>
            <div>
                <div class="poster-bottom-title">{safe_title}</div>
                <div class="poster-bottom-genre">{safe_genre}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def create_external_links(movie_title):
    """Build clean external lookup links for trailers and streaming search."""
    encoded = urllib.parse.quote_plus(str(movie_title).strip())
    return {
        "trailer": f"https://www.youtube.com/results?search_query={encoded}+official+trailer",
        "imdb": f"https://www.imdb.com/find/?q={encoded}",
        "watch": f"https://www.google.com/search?q={encoded}+where+to+watch",
    }


def select_movie_position(position):
    """Callback to switch the active movie from a recommendation card."""
    st.session_state["selected_movie_position"] = int(position)


def compute_recommendations(selected_position, selected_genre, limit):
    """Return top similar movies ranked by cosine similarity and filtered by genre."""
    similarity_scores = [
        (position, float(score))
        for position, score in enumerate(cosine_sim[selected_position])
        if position != selected_position
    ]

    if selected_genre != "All Genres":
        similarity_scores = [
            (position, score)
            for position, score in similarity_scores
            if selected_genre in get_movie_genres(movies.iloc[position]["movie_id"])
        ]

    similarity_scores.sort(key=lambda item: item[1], reverse=True)
    return similarity_scores[:limit]


# ==========================================
# 3. HEADER & UPWARD SEARCH / FILTER BAR
# ==========================================

st.markdown(
    f"""
    <div class="site-header">
        <div class="site-brand">
            <div class="brand-mark">🎬</div>
            <div>
                <div class="brand-title">CineMatch</div>
                <div class="brand-subtitle">
                    Smart content-based movie recommendations powered by machine learning
                </div>
            </div>
        </div>
        <div class="header-stat">{len(movies):,} Movies Indexed</div>
    </div>
    """,
    unsafe_allow_html=True,
)

all_genres = sorted(
    {
        genre
        for info in metadata.values()
        for genre in info.get("_genres", [])
    }
)
genre_options = ["All Genres"] + all_genres

if "selected_movie_position" not in st.session_state:
    st.session_state["selected_movie_position"] = 0

with st.container(border=True):
    search_col, filter_col, count_col, action_col = st.columns(
        [3.2, 2.0, 1.1, 1.4],
        vertical_alignment="bottom",
    )

    with search_col:
        selected_position = st.selectbox(
            "Search and select a movie",
            options=list(range(len(movies))),
            format_func=lambda pos: str(movies.iloc[pos]["title"]),
            key="selected_movie_position",
        )

    with filter_col:
        selected_genre = st.selectbox(
            "Filter by genre",
            options=genre_options,
            key="top_genre_filter",
        )

    with count_col:
        result_limit = st.selectbox(
            "Results",
            options=[8, 12, 16],
            index=0,
            key="recommendation_limit",
        )

    with action_col:
        st.button(
            "Recommend",
            type="primary",
            width="stretch",
        )


# ==========================================
# 4. SELECTED MOVIE SPOTLIGHT
# ==========================================

selected_movie = movies.iloc[selected_position]
selected_movie_id = selected_movie["movie_id"]
selected_metadata = get_movie_metadata(selected_movie_id)
selected_title = str(selected_movie["title"])
selected_overview = get_movie_overview(selected_movie)
selected_genres = get_movie_genres(selected_movie_id)

recommendations = compute_recommendations(
    selected_position=selected_position,
    selected_genre=selected_genre,
    limit=result_limit,
)

poster_batch = [(selected_movie_id, selected_title, selected_metadata)]
for rec_position, _ in recommendations:
    rec_movie = movies.iloc[rec_position]
    rec_id = rec_movie["movie_id"]
    poster_batch.append((rec_id, str(rec_movie["title"]), get_movie_metadata(rec_id)))

prefetch_posters(poster_batch)

with st.container(border=True):
    detail_left, detail_right = st.columns([1.05, 2.75], gap="large")

    with detail_left:
        render_poster_card(
            selected_movie_id,
            selected_title,
            selected_metadata,
            hero=True,
        )

    with detail_right:
        st.markdown(
            f'<h2 class="hero-title">{html.escape(selected_title)}</h2>',
            unsafe_allow_html=True,
        )

        tagline = selected_metadata.get("tagline")
        if isinstance(tagline, str) and tagline.strip():
            st.markdown(
                f'<p class="hero-tagline">“{html.escape(tagline.strip())}”</p>',
                unsafe_allow_html=True,
            )

        if selected_genres:
            pills_html = "".join(
                f'<span class="genre-pill">{html.escape(genre)}</span>'
                for genre in selected_genres
            )
            st.markdown(
                f'<div class="pill-row">{pills_html}</div>',
                unsafe_allow_html=True,
            )

        meta_chips = []
        release_date = selected_metadata.get("release_date")
        if pd.notna(release_date) and release_date:
            meta_chips.append(f"📅 {html.escape(str(release_date))}")

        runtime = selected_metadata.get("runtime")
        if pd.notna(runtime):
            try:
                runtime_mins = int(float(runtime))
                if runtime_mins > 0:
                    meta_chips.append(f"⏱️ {runtime_mins} min")
            except (TypeError, ValueError):
                pass

        rating = format_rating(selected_metadata.get("vote_average"))
        if rating:
            meta_chips.append(f"⭐ {rating}/10")

        language = selected_metadata.get("original_language")
        if isinstance(language, str) and language.strip():
            meta_chips.append(f"🌐 {html.escape(language.upper())}")

        popularity = selected_metadata.get("popularity")
        if pd.notna(popularity):
            try:
                meta_chips.append(f"🔥 {float(popularity):.1f}")
            except (TypeError, ValueError):
                pass

        if meta_chips:
            chips_html = "".join(
                f'<span class="meta-chip">{chip}</span>'
                for chip in meta_chips
            )
            st.markdown(
                f'<div class="meta-row">{chips_html}</div>',
                unsafe_allow_html=True,
            )

        overview_text = (
            html.escape(selected_overview)
            if selected_overview
            else "No synopsis available for this title."
        )
        st.markdown(
            f'<div class="hero-overview">{overview_text}</div>',
            unsafe_allow_html=True,
        )

        links = create_external_links(selected_title)
        link_col1, link_col2, link_col3 = st.columns(3)
        with link_col1:
            st.link_button(
                "▶ Watch Trailer",
                links["trailer"],
                width="stretch",
            )
        with link_col2:
            st.link_button(
                "⭐ IMDb",
                links["imdb"],
                width="stretch",
            )
        with link_col3:
            st.link_button(
                "📺 Where to Watch",
                links["watch"],
                width="stretch",
            )


# ==========================================
# 5. SIMILAR MOVIE RECOMMENDATIONS GRID
# ==========================================

filter_label = (
    f"Genre: {html.escape(selected_genre)}"
    if selected_genre != "All Genres"
    else "All Genres"
)

st.markdown(
    f"""
    <div class="section-bar">
        <h2 class="section-heading">Similar Movies You Might Enjoy</h2>
        <span class="section-subtext">
            Based on {html.escape(selected_title)} · {filter_label}
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

if not recommendations:
    st.warning(
        "No matching recommendations found for this genre filter. "
        "Try selecting 'All Genres' above."
    )
else:
    for start in range(0, len(recommendations), 4):
        row_results = recommendations[start:start + 4]
        columns = st.columns(4, gap="medium")

        for col, (position, similarity) in zip(columns, row_results):
            movie = movies.iloc[position]
            title = str(movie["title"])
            movie_id = movie["movie_id"]
            info = get_movie_metadata(movie_id)
            genres = info.get("_genres", [])
            overview = get_movie_overview(movie)
            match_percent = max(0.0, min(100.0, similarity * 100))

            with col:
                with st.container(border=True):
                    render_poster_card(
                        movie_id,
                        title,
                        info,
                        match_percent=match_percent,
                        hero=False,
                    )

                    st.markdown(
                        f'<div class="rec-title">{html.escape(title)}</div>',
                        unsafe_allow_html=True,
                    )

                    genre_text = (
                        " · ".join(genres[:3])
                        if genres
                        else "Genre unavailable"
                    )
                    st.markdown(
                        f'<div class="rec-genres">{html.escape(genre_text)}</div>',
                        unsafe_allow_html=True,
                    )

                    st.progress(match_percent / 100.0)
                    card_rating = format_rating(info.get("vote_average"))
                    score_line = (
                        f"Match: {match_percent:.1f}% · ★ {card_rating}"
                        if card_rating
                        else f"Match: {match_percent:.1f}%"
                    )
                    st.caption(score_line)

                    with st.expander("Synopsis"):
                        st.write(
                            overview
                            if overview
                            else "Synopsis unavailable in the dataset."
                        )

                    st.button(
                        "Explore Movie",
                        key=f"explore_rec_{position}",
                        on_click=select_movie_position,
                        args=(position,),
                        width="stretch",
                    )


# ==========================================
# 6. FOOTER
# ==========================================

st.markdown(
    """
    <div class="site-footer">
        CineMatch · Content-based movie recommendations powered by TF-IDF & cosine similarity
    </div>
    """,
    unsafe_allow_html=True,
)
