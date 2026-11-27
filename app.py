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
# 1. PAGE SETUP & CLEAN WEBSITE STYLES
# ==========================================

st.set_page_config(
    page_title="CineMatch | Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).resolve().parent
POSTER_CACHE_DIR = ROOT / "poster_cache"
POSTER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
_POSTER_MISSES = set()

st.markdown(
    """
    <style>
    [data-testid="stSidebar"], [data-testid="collapsedControl"],
    [data-testid="stAppDeployButton"], [data-testid="stDecoration"] { display: none !important; }
    header[data-testid="stHeader"] { background: transparent !important; height: 2.25rem !important; }
    .block-container { max-width: 1240px; padding-top: 1.1rem; padding-bottom: 3rem; }

    .site-header {
        display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 1rem;
        padding: 1.25rem 1.5rem; margin-bottom: 1.25rem; border-radius: 16px;
        background: linear-gradient(135deg, #111827 0%, #1e293b 65%, #311022 100%);
        border: 1px solid rgba(255, 255, 255, 0.10); box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }
    .site-brand { display: flex; align-items: center; gap: 0.9rem; }
    .brand-mark {
        width: 46px; height: 46px; border-radius: 12px; display: flex; align-items: center;
        justify-content: center; background: linear-gradient(135deg, #e11d48, #f97316);
        font-size: 1.45rem; box-shadow: 0 6px 16px rgba(225, 29, 72, 0.35); flex-shrink: 0;
    }
    .brand-title { margin: 0; font-size: 1.65rem; font-weight: 700; color: #f8fafc; line-height: 1.2; }
    .brand-subtitle { margin: 0.2rem 0 0 0; font-size: 0.92rem; color: #cbd5e1; }
    .header-stat {
        padding: 0.45rem 0.9rem; border-radius: 999px; background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.14); color: #e2e8f0; font-size: 0.84rem; font-weight: 600;
    }

    [data-testid="stImage"] img, .poster-fallback {
        width: 100%; aspect-ratio: 20 / 29; border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.14); box-shadow: 0 10px 24px rgba(0, 0, 0, 0.28);
    }
    [data-testid="stImage"] img { object-fit: cover; }
    .poster-fallback {
        padding: 1rem; display: flex; flex-direction: column; justify-content: space-between;
        background: linear-gradient(155deg, #1e1b4b 0%, #312e81 45%, #831843 100%);
        color: #f8fafc; box-sizing: border-box;
    }
    .poster-badge {
        padding: 0.2rem 0.55rem; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
        background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(255, 255, 255, 0.16);
    }
    .hero-title { margin: 0; font-size: 1.95rem; font-weight: 700; line-height: 1.15; }
    .hero-tagline { margin: 0.35rem 0 0.75rem 0; font-style: italic; color: #94a3b8; font-size: 0.98rem; }
    .pill-row, .meta-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.6rem 0 0.9rem 0; }
    .genre-pill {
        padding: 0.25rem 0.7rem; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
        background: rgba(225, 29, 72, 0.14); color: #fda4af; border: 1px solid rgba(225, 29, 72, 0.32);
    }
    .meta-chip {
        padding: 0.35rem 0.75rem; border-radius: 8px; font-size: 0.84rem; color: #e2e8f0;
        background: rgba(148, 163, 184, 0.10); border: 1px solid rgba(148, 163, 184, 0.18);
    }
    .hero-overview { color: #cbd5e1; font-size: 0.96rem; line-height: 1.6; margin-bottom: 1rem; }
    .rec-title {
        font-size: 1.0rem; font-weight: 700; line-height: 1.3; height: 2.6rem; margin-bottom: 0.25rem;
        display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
    }
    .rec-genres {
        font-size: 0.8rem; color: #94a3b8; min-height: 1.25rem; margin-bottom: 0.55rem;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .section-bar {
        display: flex; flex-wrap: wrap; justify-content: space-between;
        align-items: baseline; gap: 0.75rem; margin: 1.25rem 0 0.75rem 0;
    }
    .section-heading { margin: 0; font-size: 1.35rem; font-weight: 700; }
    .section-subtext { font-size: 0.88rem; color: #94a3b8; }
    .site-footer {
        margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid rgba(148, 163, 184, 0.16);
        text-align: center; font-size: 0.84rem; color: #94a3b8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 2. DATA LOADING & CONTENT-BASED MODEL
# ==========================================

def normalize_id(value):
    """Convert numeric or string movie IDs into a clean integer string."""
    try:
        return str(int(float(value)))
    except (TypeError, ValueError, OverflowError):
        return None


def _parse_names(raw_value, limit=None, job=None):
    """Extract name strings from serialized TMDB JSON/list columns."""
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


def build_model_from_csv():
    """Build the movie DataFrame and TF-IDF cosine similarity matrix from CSV files."""
    movies_csv = ROOT / "tmdb_5000_movies.csv"
    credits_csv = ROOT / "tmdb_5000_credits.csv"
    if not movies_csv.exists() or not credits_csv.exists():
        raise FileNotFoundError("Missing movie_data.pkl and TMDB CSV files.")

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    merged = pd.read_csv(movies_csv).merge(pd.read_csv(credits_csv), on="title")
    merged = merged[["movie_id", "title", "overview", "genres", "keywords", "cast", "crew"]].copy()

    tags = [
        " ".join(g + k + c + d).lower()
        for g, k, c, d in zip(
            merged["genres"].apply(_parse_names),
            merged["keywords"].apply(_parse_names),
            merged["cast"].apply(lambda v: _parse_names(v, limit=3)),
            merged["crew"].apply(lambda v: _parse_names(v, job="Director")),
        )
    ]
    movies_df = merged[["movie_id", "title", "overview"]].copy()
    movies_df["tags"] = tags

    tfidf_matrix = TfidfVectorizer(stop_words="english").fit_transform(movies_df["tags"]).astype(np.float32)
    return movies_df.reset_index(drop=True), cosine_similarity(tfidf_matrix, tfidf_matrix)


@st.cache_resource(show_spinner="Loading recommendation engine...")
def load_movie_data():
    """Load precomputed pickle locally or build TF-IDF similarity from CSVs in cloud."""
    pkl_path = ROOT / "movie_data.pkl"
    if pkl_path.exists():
        try:
            with open(pkl_path, "rb") as file:
                movies_df, sim_matrix = pickle.load(file)
            if {"movie_id", "title", "overview", "tags"}.issubset(movies_df.columns) and len(movies_df) == len(sim_matrix):
                return movies_df.reset_index(drop=True), sim_matrix
        except (OSError, EOFError, ValueError, AttributeError, ModuleNotFoundError, pickle.UnpicklingError):
            pass
    return build_model_from_csv()


@st.cache_data
def load_movie_metadata():
    """Load movie details and genres from tmdb_5000_movies.csv."""
    csv_path = ROOT / "tmdb_5000_movies.csv"
    if not csv_path.exists():
        return {}

    metadata_map = {}
    for _, row in pd.read_csv(csv_path).iterrows():
        movie_id = normalize_id(row.get("id", row.get("movie_id")))
        if movie_id is None:
            continue
        info = row.to_dict()
        try:
            raw_genres = json.loads(info["genres"]) if isinstance(info.get("genres"), str) else []
        except (json.JSONDecodeError, TypeError):
            raw_genres = []
        info["_genres"] = [g["name"] for g in raw_genres if isinstance(g, dict) and g.get("name")]
        metadata_map[movie_id] = info
    return metadata_map


try:
    movies, cosine_sim = load_movie_data()
except Exception as error:
    st.error(f"Could not load the movie model: {error}")
    st.stop()

if movies.empty:
    st.error("Your dataset contains no movies.")
    st.stop()

metadata = load_movie_metadata()


def get_info(movie_id):
    key = normalize_id(movie_id)
    return metadata.get(key, {}) if key is not None else {}


def format_year(release_date):
    if pd.isna(release_date) or not release_date:
        return None
    text = str(release_date).strip()
    return text[:4] if len(text) >= 4 and text[:4].isdigit() else text


def format_rating(value):
    if pd.isna(value):
        return None
    try:
        return f"{float(value):.1f}"
    except (TypeError, ValueError):
        return None


# ==========================================
# 3. POSTER FETCHING & LOCAL CACHE
# ==========================================

def _norm_title(title):
    ascii_text = unicodedata.normalize("NFKD", str(title)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", " ", ascii_text.lower()).strip()


def _fetch_and_cache_poster(movie_id, title, year):
    """Fetch a movie poster via IMDb public suggestion JSON and cache as 400x580 JPEG."""
    key = normalize_id(movie_id)
    if key is None:
        return None

    cache_path = POSTER_CACHE_DIR / f"{key}.jpg"
    if cache_path.exists():
        return str(cache_path)
    if key in _POSTER_MISSES:
        return None

    target_norm = _norm_title(title)
    slug = target_norm.replace(" ", "_")
    if not slug:
        _POSTER_MISSES.add(key)
        return None

    bucket = slug[0] if slug[0].isalnum() else "x"
    sug_url = f"https://v3.sg.media-imdb.com/suggestion/{bucket}/{urllib.parse.quote(slug)}.json"

    try:
        resp = requests.get(sug_url, headers=HEADERS, timeout=4)
        items = resp.json().get("d", []) if resp.status_code == 200 else []
    except (requests.RequestException, ValueError):
        items = []

    target_words = set(target_norm.split())
    best_score, best_url = -1, None
    for item in items:
        img_url = (item.get("i") or {}).get("imageUrl") if isinstance(item, dict) else None
        kind = str(item.get("q") or "").lower()
        if not img_url or (kind and kind not in {"feature", "tv movie", "video", "tv special", "short"}):
            continue

        item_norm = _norm_title(item.get("l") or "")
        exact = item_norm == target_norm
        overlap = len(target_words & set(item_norm.split())) / max(1, len(target_words | set(item_norm.split())))
        if not exact and overlap < 0.6:
            continue

        year_diff = None
        if year and str(year).isdigit() and item.get("y"):
            try:
                year_diff = abs(int(item["y"]) - int(year))
            except (TypeError, ValueError):
                year_diff = None
        if year_diff is not None and year_diff > 2 and not exact:
            continue

        score = (100 if exact else int(overlap * 60)) + (30 if year_diff == 0 else (15 if year_diff == 1 else 0))
        if score > best_score:
            best_score, best_url = score, img_url

    if best_url:
        try:
            img_url = best_url.replace("._V1_.", "._V1_UX500_.") if "._V1_." in best_url else best_url
            img_resp = requests.get(img_url, headers=HEADERS, timeout=5)
            img_resp.raise_for_status()
            if img_resp.headers.get("Content-Type", "").startswith("image/"):
                fitted = ImageOps.fit(Image.open(BytesIO(img_resp.content)).convert("RGB"), (400, 580), method=Image.Resampling.LANCZOS)
                tmp_path = POSTER_CACHE_DIR / f"{key}.{os.getpid()}.tmp.jpg"
                fitted.save(tmp_path, format="JPEG", quality=88)
                os.replace(tmp_path, cache_path)
                return str(cache_path)
        except (requests.RequestException, OSError, ValueError):
            pass

    _POSTER_MISSES.add(key)
    return None


def prefetch_posters(movie_items):
    """Download uncached posters concurrently for smooth rendering."""
    tasks = [
        (normalize_id(mid), title, format_year(info.get("release_date")))
        for mid, title, info in movie_items
        if normalize_id(mid) and not (POSTER_CACHE_DIR / f"{normalize_id(mid)}.jpg").exists() and normalize_id(mid) not in _POSTER_MISSES
    ]
    if not tasks:
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        concurrent.futures.wait([pool.submit(_fetch_and_cache_poster, k, t, y) for k, t, y in tasks], timeout=10)


def render_poster(movie_id, title, info, match_percent=None):
    """Display the cached poster image or a matching 20:29 fallback card."""
    year = format_year(info.get("release_date"))
    cached = _fetch_and_cache_poster(movie_id, title, year)
    if cached and Path(cached).exists():
        st.image(cached, width="stretch")
        return

    badge = f"{match_percent:.0f}% Match" if match_percent is not None else (year or "Film")
    genres = " · ".join(info.get("_genres", [])[:2]) or "Feature Film"
    st.markdown(
        f"""
        <div class="poster-fallback">
            <div><span class="poster-badge">{html.escape(badge)}</span></div>
            <div>
                <div style="font-weight:700; font-size:1rem;">{html.escape(str(title))}</div>
                <div style="font-size:0.78rem; color:#cbd5e1; margin-top:0.2rem;">{html.escape(genres)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# 4. RECOMMENDATION ENGINE & UI HELPERS
# ==========================================

def _safe_float(val):
    if val is None or pd.isna(val):
        return 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def get_genre_positions(selected_genre):
    """Return dataset row indices matching the selected genre."""
    if selected_genre == "All Genres":
        return list(range(len(movies)))
    return [
        pos
        for pos in range(len(movies))
        if selected_genre in get_info(movies.iloc[pos]["movie_id"]).get("_genres", [])
    ]


def get_popular_movies(positions, limit):
    """Return top movies from positions sorted by TMDB popularity."""
    ranked = sorted(
        positions,
        key=lambda pos: _safe_float(get_info(movies.iloc[pos]["movie_id"]).get("popularity")),
        reverse=True,
    )
    return [(pos, None) for pos in ranked[:limit]]


def compute_recommendations(selected_position, selected_genre, limit):
    """Rank similar movies by cosine similarity and apply optional genre filtering."""
    scores = [
        (pos, float(score))
        for pos, score in enumerate(cosine_sim[selected_position])
        if pos != selected_position
    ]
    if selected_genre != "All Genres":
        scores = [
            (pos, score)
            for pos, score in scores
            if selected_genre in get_info(movies.iloc[pos]["movie_id"]).get("_genres", [])
        ]
    scores.sort(key=lambda item: item[1], reverse=True)
    return scores[:limit]


def select_movie(position):
    st.session_state["selected_movie_position"] = int(position)


def on_genre_change():
    """Clear selected movie when it does not belong to the newly chosen genre."""
    new_genre = st.session_state.get("top_genre_filter", "All Genres")
    current_pos = st.session_state.get("selected_movie_position")
    if new_genre == "All Genres":
        if current_pos is None:
            st.session_state["selected_movie_position"] = 0
        return
    if current_pos is not None:
        current_genres = get_info(movies.iloc[current_pos]["movie_id"]).get("_genres", [])
        if new_genre not in current_genres:
            st.session_state["selected_movie_position"] = None


def render_movie_grid(card_items):
    """Render a uniform 4-column grid of movie recommendation or browse cards."""
    for start in range(0, len(card_items), 4):
        row = card_items[start:start + 4]
        for col, (pos, similarity) in zip(st.columns(4, gap="medium"), row):
            movie = movies.iloc[pos]
            title = str(movie["title"])
            mid = movie["movie_id"]
            info = get_info(mid)
            overview = str(movie.get("overview") or info.get("overview") or "").strip()
            card_rating = format_rating(info.get("vote_average"))
            year = format_year(info.get("release_date"))
            match_pct = max(0.0, min(100.0, similarity * 100)) if similarity is not None else None

            with col:
                with st.container(border=True):
                    render_poster(mid, title, info, match_percent=match_pct)
                    st.markdown(f'<div class="rec-title">{html.escape(title)}</div>', unsafe_allow_html=True)
                    st.markdown(
                        f'<div class="rec-genres">{html.escape(" · ".join(info.get("_genres", [])[:3]) or "Genre unavailable")}</div>',
                        unsafe_allow_html=True,
                    )
                    if match_pct is not None:
                        st.progress(match_pct / 100.0)
                        st.caption(f"Match: {match_pct:.1f}% · ★ {card_rating}" if card_rating else f"Match: {match_pct:.1f}%")
                    else:
                        details = [part for part in (f"★ {card_rating}" if card_rating else None, year) if part]
                        st.caption(" · ".join(details) if details else "Feature Film")
                    with st.expander("Synopsis"):
                        st.write(overview or "Synopsis unavailable in the dataset.")
                    st.button("Explore Movie", key=f"explore_{pos}", on_click=select_movie, args=(pos,), width="stretch")


# ==========================================
# 5. HEADER & TOP SEARCH / FILTER BAR
# ==========================================

st.markdown(
    f"""
    <div class="site-header">
        <div class="site-brand">
            <div class="brand-mark">🎬</div>
            <div>
                <div class="brand-title">CineMatch</div>
                <div class="brand-subtitle">Content-based movie recommendations powered by TF-IDF &amp; cosine similarity</div>
            </div>
        </div>
        <div class="header-stat">{len(movies):,} Movies Indexed</div>
    </div>
    """,
    unsafe_allow_html=True,
)

all_genres = sorted({genre for info in metadata.values() for genre in info.get("_genres", [])})
if "top_genre_filter" not in st.session_state:
    st.session_state["top_genre_filter"] = "All Genres"
if "selected_movie_position" not in st.session_state:
    st.session_state["selected_movie_position"] = 0

active_genre = st.session_state["top_genre_filter"]
filtered_positions = get_genre_positions(active_genre)
search_placeholder = (
    f"Select a {active_genre} movie ({len(filtered_positions):,} found)..."
    if active_genre != "All Genres"
    else "Search and select a movie..."
)

with st.container(border=True):
    search_col, filter_col, count_col, action_col = st.columns([3.2, 2.0, 1.1, 1.4], vertical_alignment="bottom")
    with search_col:
        selected_position = st.selectbox(
            "Search and select a movie",
            options=filtered_positions,
            index=None,
            placeholder=search_placeholder,
            format_func=lambda pos: str(movies.iloc[pos]["title"]),
            key="selected_movie_position",
        )
    with filter_col:
        selected_genre = st.selectbox(
            "Filter by genre",
            options=["All Genres"] + all_genres,
            key="top_genre_filter",
            on_change=on_genre_change,
        )
    with count_col:
        result_limit = st.selectbox("Results", options=[8, 12, 16], index=0, key="recommendation_limit")
    with action_col:
        st.button("Recommend", type="primary", width="stretch")


# ==========================================
# 6. SELECTED MOVIE SPOTLIGHT & RECOMMENDATIONS
# ==========================================

if selected_position is None:
    browse_items = get_popular_movies(filtered_positions, result_limit)
    prefetch_posters(
        [(movies.iloc[pos]["movie_id"], str(movies.iloc[pos]["title"]), get_info(movies.iloc[pos]["movie_id"])) for pos, _ in browse_items]
    )
    heading_text = f"Popular {html.escape(selected_genre)} Movies" if selected_genre != "All Genres" else "Popular Movies"
    st.markdown(
        f"""
        <div class="section-bar">
            <h2 class="section-heading">{heading_text}</h2>
            <span class="section-subtext">{len(filtered_positions):,} matching movies · Pick one above or click Explore Movie</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not browse_items:
        st.warning("No movies found for this genre.")
    else:
        render_movie_grid(browse_items)
else:
    selected_movie = movies.iloc[selected_position]
    selected_id = selected_movie["movie_id"]
    selected_info = get_info(selected_id)
    selected_title = str(selected_movie["title"])
    selected_overview = str(selected_movie.get("overview") or selected_info.get("overview") or "").strip()

    recommendations = compute_recommendations(selected_position, selected_genre, result_limit)
    prefetch_posters(
        [(selected_id, selected_title, selected_info)]
        + [(movies.iloc[pos]["movie_id"], str(movies.iloc[pos]["title"]), get_info(movies.iloc[pos]["movie_id"])) for pos, _ in recommendations]
    )

    with st.container(border=True):
        detail_left, detail_right = st.columns([1.05, 2.75], gap="large")
        with detail_left:
            render_poster(selected_id, selected_title, selected_info)

        with detail_right:
            st.markdown(f'<h2 class="hero-title">{html.escape(selected_title)}</h2>', unsafe_allow_html=True)

            tagline = selected_info.get("tagline")
            if isinstance(tagline, str) and tagline.strip():
                st.markdown(f'<p class="hero-tagline">“{html.escape(tagline.strip())}”</p>', unsafe_allow_html=True)

            genres = selected_info.get("_genres", [])
            if genres:
                st.markdown(
                    '<div class="pill-row">' + "".join(f'<span class="genre-pill">{html.escape(g)}</span>' for g in genres) + "</div>",
                    unsafe_allow_html=True,
                )

            chips = []
            if pd.notna(selected_info.get("release_date")) and selected_info.get("release_date"):
                chips.append(f"📅 {html.escape(str(selected_info['release_date']))}")
            if pd.notna(selected_info.get("runtime")) and float(selected_info["runtime"] or 0) > 0:
                chips.append(f"⏱️ {int(float(selected_info['runtime']))} min")
            rating = format_rating(selected_info.get("vote_average"))
            if rating:
                chips.append(f"⭐ {rating}/10")
            if isinstance(selected_info.get("original_language"), str) and selected_info["original_language"].strip():
                chips.append(f"🌐 {html.escape(selected_info['original_language'].upper())}")
            if pd.notna(selected_info.get("popularity")):
                chips.append(f"🔥 {float(selected_info['popularity']):.1f}")
            if chips:
                st.markdown('<div class="meta-row">' + "".join(f'<span class="meta-chip">{c}</span>' for c in chips) + "</div>", unsafe_allow_html=True)

            st.markdown(
                f'<div class="hero-overview">{html.escape(selected_overview) if selected_overview else "No synopsis available for this title."}</div>',
                unsafe_allow_html=True,
            )

            encoded = urllib.parse.quote_plus(selected_title.strip())
            c1, c2, c3 = st.columns(3)
            c1.link_button("▶ Watch Trailer", f"https://www.youtube.com/results?search_query={encoded}+official+trailer", width="stretch")
            c2.link_button("⭐ IMDb", f"https://www.imdb.com/find/?q={encoded}", width="stretch")
            c3.link_button("📺 Where to Watch", f"https://www.google.com/search?q={encoded}+where+to+watch", width="stretch")

    filter_label = f"Genre: {html.escape(selected_genre)}" if selected_genre != "All Genres" else "All Genres"
    st.markdown(
        f"""
        <div class="section-bar">
            <h2 class="section-heading">Similar Movies You Might Enjoy</h2>
            <span class="section-subtext">Based on {html.escape(selected_title)} · {filter_label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not recommendations:
        st.warning("No matching recommendations found for this genre filter. Try selecting 'All Genres' above.")
    else:
        render_movie_grid(recommendations)

st.markdown(
    '<div class="site-footer">CineMatch · Content-based movie recommendations powered by TF-IDF &amp; cosine similarity</div>',
    unsafe_allow_html=True,
)
