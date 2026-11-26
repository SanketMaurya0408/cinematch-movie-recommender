# CineMatch — College Minor Project Presentation (PPT) Blueprint

Use this 11-slide structure to prepare your PowerPoint / Google Slides deck for the minor project evaluation.

---

## Slide 1: Title Slide
- **Title:** CineMatch — Content-Based Movie Recommendation System Using TF-IDF & Cosine Similarity
- **Subtitle:** Minor Project Submission
- **Presented By:** Sanket Maurya | `[Roll No.]` | `[Branch & Semester]`
- **Guided By:** `[Faculty Guide Name]` | `[Department & College Name]`
- **Live URL:** `https://cinematch-movie-recommender-f9tyz3tpwyn9e7urghmapk.streamlit.app/`

## Slide 2: Problem Statement & Motivation
- Streaming libraries contain thousands of movies, creating **information overload**.
- New users have no rating history (**Cold-Start Problem**), making pure collaborative filtering ineffective initially.
- **Goal:** Build a fast, intuitive web app that recommends topically and stylistically similar movies using metadata and machine learning, accessible on desktop and mobile.

## Slide 3: Objectives
- Preprocess TMDB 5000 movies & credits datasets into unified content tags (`genres`, `keywords`, `top 3 cast`, `director`).
- Vectorize tags using **TF-IDF** and compute pairwise **Cosine Similarity**.
- Design a clean, responsive **Streamlit** web interface with top-bar genre filtering and real movie poster caching.
- Deploy online via **GitHub + Streamlit Community Cloud** with automatic CSV-fallback model generation.

## Slide 4: Literature Review & Comparison
| Approach | Input Signal | Pros | Limitations |
| :--- | :--- | :--- | :--- |
| Collaborative Filtering | User ratings/history | Discovers cross-genre taste | Cold-start for new users/items |
| **Content-Based (Ours)** | Movie metadata tags | Simple, zero user history needed, explainable | Limited to feature similarity |

## Slide 5: Dataset & Feature Engineering
- **Sources:** `tmdb_5000_movies.csv` (4,803 rows, 20 cols) + `tmdb_5000_credits.csv` (4,803 rows, 4 cols).
- **Merged Dataset:** `4,809` movie records across **20 unique genres**.
- **Feature Pipeline:**
  1. Parse JSON/literal columns via `ast.literal_eval()`
  2. Extract `genres`, `keywords`, top-3 `cast`, and `Director` from `crew`
  3. Concatenate & lowercase into `tags` column

## Slide 6: System Architecture & ML Methodology
- Insert the **Architecture Diagram** (from Chapter 5 of the Thesis PDF).
- Highlight:
  - **TF-IDF:** Down-weights frequent generic words, emphasizes unique themes/actors.
  - **Cosine Similarity:** $\cos(\theta) = \frac{A \cdot B}{\|A\|\|B\|}$ across `4,809 × 4,809` matrix.
  - **Query Speed:** `< 10 ms` per lookup; `5.35s` cold-start CSV rebuild in `float32`.

## Slide 7: Technology Stack & Implementation Highlights
- **Language & ML:** Python 3.13, Scikit-Learn (`TfidfVectorizer`, `cosine_similarity`), Pandas, NumPy.
- **Web Framework:** Streamlit (custom CSS, `@st.cache_resource`, `@st.cache_data`).
- **Poster Pipeline:** Keyless IMDb suggestion API + `ThreadPoolExecutor(8)` + Pillow `400×580` fit + `poster_cache/` disk caching.
- **Deployment:** Git + GitHub + Streamlit Community Cloud.

## Slide 8: Live Output — Iron Man (Action / Sci-Fi)
- Embed `screenshots/01_iron_man_spotlight.png` & `screenshots/01_iron_man_recommendations.png`.
- Key Output Metrics:
  - `Iron Man 2` (**62.4%**), `Iron Man 3` (**55.2%**), `Avengers: Age of Ultron` (**47.1%**), `The Avengers` (**46.9%**), `Captain America: Civil War` (**43.7%**).

## Slide 9: Live Output — The Dark Knight & Spider-Man
- Embed `screenshots/02_dark_knight_recommendations.png` & `screenshots/03_spiderman_recommendations.png`.
- Show how the model clusters franchise sequels, directors (Christopher Nolan), and shared universes accurately (`Batman Begins` **47.5%**, `The Dark Knight Rises` **44.7%`; `Spider-Man 3` **43.5%**, `Spider-Man 2` **39.0%**).

## Slide 10: Cloud Deployment & Testing Results
- **CSV Fallback Parity Test:** `max_diff = 2.38e-07` (`float32` vs `float64` pickle), `100%` top-5 match parity.
- **GitHub Optimization:** Skipped 187 MB `movie_data.pkl` via `.gitignore` -> repo stays under 46 MB.
- **Mobile Ready:** Deployed permanently on Streamlit Community Cloud.

## Slide 11: Conclusion & Future Scope
- **Conclusion:** Delivered an accurate, responsive, mobile-accessible ML movie recommendation web application.
- **Future Scope:** Transformer-based semantic embeddings (SBERT) over full plot synopses, live TMDB sync for latest releases, and ID-based dataset merge.
- **Thank You / Q&A**
