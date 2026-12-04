"""Unit tests for recommender.py, the pure logic behind the app."""

import numpy as np
import pandas as pd
import pytest

import recommender as r

# ── normalize_id ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("value", "expected"),
    [(19995, "19995"), (19995.0, "19995"), ("19995", "19995"), ("19995.0", "19995"), (np.int64(7), "7")],
)
def test_normalize_id_gives_a_clean_integer_string(value, expected):
    assert r.normalize_id(value) == expected


@pytest.mark.parametrize("value", [None, "", "abc", float("nan"), float("inf")])
def test_normalize_id_returns_none_for_bad_values(value):
    assert r.normalize_id(value) is None


# ── parse_names / parse_genre_names ────────────────────────────────────────────

CAST = "[{'name': 'A', 'order': 0}, {'name': 'B'}, {'name': 'C'}, {'name': 'D'}]"
CREW = "[{'name': 'Writer W', 'job': 'Writer'}, {'name': 'Director D', 'job': 'Director'}]"


def test_parse_names_returns_every_name_by_default():
    assert r.parse_names(CAST) == ["A", "B", "C", "D"]


def test_parse_names_limit_keeps_the_first_entries():
    assert r.parse_names(CAST, limit=3) == ["A", "B", "C"]


def test_parse_names_job_picks_only_that_job():
    assert r.parse_names(CREW, job="Director") == ["Director D"]


@pytest.mark.parametrize("raw", [None, 5, "", "   ", "not a list", "{'name': 'x'}", "[1, 2]", "[{'id': 1}]"])
def test_parse_names_is_forgiving_about_bad_input(raw):
    assert r.parse_names(raw) == []


def test_parse_genre_names_reads_the_json_column():
    raw = '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]'
    assert r.parse_genre_names(raw) == ["Action", "Adventure"]


@pytest.mark.parametrize("raw", [None, float("nan"), "", "not json", "[1]", '[{"id": 1}]'])
def test_parse_genre_names_is_forgiving_about_bad_input(raw):
    assert r.parse_genre_names(raw) == []


# ── rank_similar ───────────────────────────────────────────────────────────────

ROW = [1.0, 0.2, 0.9, 0.5, 0.9]


def test_rank_similar_excludes_the_selected_movie_and_sorts_descending():
    ranked = r.rank_similar(ROW, selected_position=0, limit=10)
    assert [pos for pos, _ in ranked] == [2, 4, 3, 1]  # ties keep dataset order
    assert [score for _, score in ranked] == sorted((s for _, s in ranked), reverse=True)


def test_rank_similar_respects_the_limit():
    assert len(r.rank_similar(ROW, 0, limit=2)) == 2


def test_rank_similar_genre_filter_restricts_candidates():
    ranked = r.rank_similar(ROW, 0, limit=10, allowed_positions={1, 3})
    assert [pos for pos, _ in ranked] == [3, 1]


def test_rank_similar_never_returns_the_selected_movie_even_if_allowed():
    ranked = r.rank_similar(ROW, 0, limit=10, allowed_positions={0, 1})
    assert [pos for pos, _ in ranked] == [1]


def test_rank_similar_with_no_matches_returns_an_empty_list():
    assert r.rank_similar(ROW, 0, limit=5, allowed_positions=set()) == []


def test_rank_similar_scores_are_plain_floats():
    ranked = r.rank_similar(np.array(ROW, dtype=np.float32), 0, limit=1)
    assert type(ranked[0][1]) is float


# ── safe_float ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("value", "expected"), [(3, 3.0), ("2.5", 2.5), (None, 0.0), (float("nan"), 0.0), ("x", 0.0)])
def test_safe_float(value, expected):
    assert r.safe_float(value) == expected


# ── build_model on a tiny synthetic dataset ────────────────────────────────────


def _tiny_tables():
    def row(movie_id, title, genre, keyword, actor, director):
        movie = {
            "movie_id": movie_id, "title": title, "overview": f"About {title}",
            "genres": f"[{{'name': '{genre}'}}]", "keywords": f"[{{'name': '{keyword}'}}]",
        }
        credit = {
            "title": title,
            "cast": f"[{{'name': '{actor}'}}]",
            "crew": f"[{{'name': '{director}', 'job': 'Director'}}]",
        }
        return movie, credit

    rows = [
        row(1, "Space One", "scifi", "space", "ann", "dee"),
        row(2, "Space Two", "scifi", "space", "ann", "dee"),
        row(3, "Kitchen Drama", "drama", "cooking", "bob", "eve"),
    ]
    return pd.DataFrame([m for m, _ in rows]), pd.DataFrame([c for _, c in rows])


def test_build_model_shape_and_columns():
    movies, sim = r.build_model(*_tiny_tables())
    assert list(movies.columns) == ["movie_id", "title", "overview", "tags"]
    assert sim.shape == (3, 3)
    assert np.allclose(np.diag(sim), 1.0)


def test_build_model_tags_combine_genre_keyword_cast_and_director_in_lowercase():
    movies, _ = r.build_model(*_tiny_tables())
    assert movies.loc[0, "tags"] == "scifi space ann dee"


def test_similar_movies_rank_first():
    movies, sim = r.build_model(*_tiny_tables())
    top = r.rank_similar(sim[0], 0, limit=1)[0][0]
    assert movies.loc[top, "title"] == "Space Two"
    assert sim[0][2] == pytest.approx(0.0)


def test_build_model_from_csv_reports_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        r.build_model_from_csv(tmp_path)
