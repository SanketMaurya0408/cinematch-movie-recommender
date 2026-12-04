# CineMatch

A content-based movie recommender. Pick a movie you like and CineMatch ranks the most similar titles in the TMDB 5000 dataset, optionally narrowed to a genre.

**[Live demo](https://cinematch-movie-recommender-f9tyz3tpwyn9e7urghmapk.streamlit.app/)** · Built with Python, Streamlit, scikit-learn and pandas

![Recommendations for Iron Man](College_Minor_Project_Report/screenshots/01_iron_man_recommendations.png)

## How it works

1. **Merge** `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` on title.
2. **Build a "tags" document** for every movie from its genres, keywords, top three cast members and director.
3. **Vectorize** the tags with TF-IDF (English stop words removed).
4. **Rank by cosine similarity** between the selected movie and every other movie, then apply the optional genre filter and return the top 8, 12 or 16.

```text
CSV data ► tags (genres + keywords + cast + director) ► TF-IDF ► cosine similarity ► top-N + genre filter
```

TF-IDF down-weights terms that appear in many movies (like "drama") and up-weights distinctive ones (a director's name, a rare keyword), which is why results feel specific rather than just "same genre".

## Features

- Search any of the ~4,800 movies in the dataset and get similarity-ranked recommendations with match percentages
- Genre-first filtering and browsing
- Poster, year and rating on every card, with posters fetched and cached on demand
- Spotlight view for the selected movie
- A precomputed model is optional: without `movie_data.pkl` the app builds the similarity matrix from the CSVs on startup

## Screenshots

| Dark Knight | Spider-Man | Comedy genre browse |
| --- | --- | --- |
| ![The Dark Knight](College_Minor_Project_Report/screenshots/02_dark_knight_recommendations.png) | ![Spider-Man](College_Minor_Project_Report/screenshots/03_spiderman_recommendations.png) | ![Comedy browse](College_Minor_Project_Report/screenshots/04_comedy_genre_browse.png) |

## Run it locally

```bash
git clone https://github.com/SanketMaurya0408/cinematch-movie-recommender.git
cd cinematch-movie-recommender
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first run builds the similarity matrix from the CSV files, which takes a short while.

## Project structure

```text
├── app.py                         Streamlit interface, caching and poster fetching
├── recommender.py                 recommendation logic (no Streamlit, fully tested)
├── tests/                         pytest suite
├── Movie_Recommendation_System.ipynb   exploration and model-building notebook
├── tmdb_5000_movies.csv           dataset (TMDB 5000)
├── tmdb_5000_credits.csv          cast and crew data
├── requirements.txt
├── requirements-dev.txt           adds pytest and ruff
└── College_Minor_Project_Report/  thesis, presentation and viva material
```

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The tests cover the parsing and ranking logic on small synthetic data, golden results on the real dataset (for example, Iron Man's top matches are Iron Man 2 and Iron Man 3) and a smoke test that starts the Streamlit app. CI runs them on Python 3.11 and 3.12 for every push and pull request.

## Data

The [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) from Kaggle. Poster images are looked up at runtime and are not stored in this repository.

## Limitations

- Content-based only: it uses movie metadata, not user ratings, so it cannot learn personal taste.
- Limited to the movies in the TMDB 5000 dataset.
- Posters depend on an external lookup and may be missing for some titles.

## Author

Built by [Sanket Maurya](https://github.com/SanketMaurya0408) · [Portfolio](https://sanket-verse.vercel.app)

## License

MIT. See [LICENSE](LICENSE). The TMDB data in the CSV files has its own terms (see the dataset page above).
