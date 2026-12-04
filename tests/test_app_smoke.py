"""Smoke test: the Streamlit app starts, loads the model and renders without errors."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parent.parent / "app.py"


def test_app_loads_and_shows_every_movie_and_genre():
    at = AppTest.from_file(str(APP), default_timeout=180).run()

    assert not at.exception
    assert not at.error
    movie_box, genre_box, limit_box = at.selectbox
    assert len(movie_box.options) == 4809
    assert genre_box.options[0] == "All Genres"
    assert list(limit_box.options) == ["8", "12", "16"]


def test_choosing_a_movie_and_genre_does_not_crash():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.selectbox[0].set_value("Iron Man")
    at.selectbox[1].set_value("Action")
    at.run()
    assert not at.exception
