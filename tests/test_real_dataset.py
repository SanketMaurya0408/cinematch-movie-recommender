"""Golden tests on the real TMDB 5000 data shipped with the repo.

The expected values were captured from the original app.py before the logic moved into
recommender.py, so they guard against the refactor (or a later change) shifting results.
"""

from pathlib import Path

import pytest

import recommender as r

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def model():
    return r.build_model_from_csv(ROOT)


def _titles(model, title, limit=5, allowed=None):
    movies, sim = model
    pos = int(movies.index[movies["title"] == title][0])
    return [movies.iloc[p]["title"] for p, _ in r.rank_similar(sim[pos], pos, limit, allowed)]


def test_dataset_size(model):
    movies, sim = model
    assert len(movies) == 4809  # 4803 movies; duplicate titles add rows in the merge
    assert sim.shape == (4809, 4809)


def test_iron_man_recommendations(model):
    assert _titles(model, "Iron Man")[:3] == ["Iron Man 2", "Iron Man 3", "Avengers: Age of Ultron"]


def test_similarity_is_symmetric_and_bounded(model):
    _, sim = model
    block = sim[:200, :200]
    assert abs(block - block.T).max() < 1e-6
    assert block.min() >= -1e-6
    assert block.max() <= 1 + 1e-5


def test_every_movie_has_a_nonempty_tag_string_mostly(model):
    movies, _ = model
    assert (movies["tags"].str.len() > 0).mean() > 0.99
