# CineMatch — College Minor Project Viva Preparation Guide

**Project Title:** CineMatch: Content-Based Movie Recommendation System Using TF-IDF and Cosine Similarity  
**Student:** Sanket Maurya  
**Live App URL:** https://cinematch-movie-recommender-f9tyz3tpwyn9e7urghmapk.streamlit.app/  
**GitHub Repository:** https://github.com/SanketMaurya0408/cinematch-movie-recommender  

---

## 1. Two-Minute Oral Pitch (Memorize This Flow)

> *"Good morning/afternoon Sir/Ma'am. My minor project is **CineMatch**, a Content-Based Movie Recommendation System built with Python, Scikit-Learn, and Streamlit.*
>
> *Modern streaming platforms contain thousands of titles, causing choice overload for viewers. CineMatch solves this using the TMDB 5000 dataset (4,803 movies merged with credits into 4,809 indexed records). For each movie, I extracted four key content signals: genres, plot keywords, top 3 lead actors, and the director, combined them into a normalized text profile (`tags`), and converted them into numerical feature vectors using **TF-IDF (Term Frequency–Inverse Document Frequency)**.*
>
> *I then computed pairwise **Cosine Similarity** across all 4,809 movies to rank the closest matches in milliseconds. On top of the ML engine, I built a clean single-page web interface in Streamlit featuring top-positioned genre filtering across 20 genres, automatic real-time movie poster retrieval and `400×580` caching, trailer/IMDb/streaming lookup links, and one-click exploration across recommended movies.*
>
> *Finally, I solved the 187 MB model deployment limitation on GitHub by implementing an automatic `float32` TF-IDF fallback builder in `app.py` and deployed the project live on Streamlit Community Cloud so it can be accessed on any laptop or mobile phone."*

---

## 2. Live Demo Checklist During College Viva (3–4 Minutes)

Show the examiner in this exact sequence (on laptop or phone):
1. **Open the live cloud link** (`https://cinematch-movie-recommender-f9tyz3tpwyn9e7urghmapk.streamlit.app/`) — mention it runs in the cloud without needing local setup.
2. **Search `Iron Man`**:
   - Show the **Spotlight Card** (poster, tagline, genres, release date, runtime, TMDB score, synopsis, and Watch Trailer / IMDb / Where to Watch buttons).
   - Scroll to **Similar Movies You Might Enjoy**: point out `Iron Man 2 (62.4%)`, `Iron Man 3 (55.2%)`, `Avengers: Age of Ultron (47.1%)`, `The Avengers (46.9%)`.
3. **Demonstrate the Top Genre Filter**:
   - Change **Filter by genre** at the top from `All Genres` to `Science Fiction` or `Drama` — show how recommendations update instantly while keeping the target movie selected.
4. **Demonstrate Interactive Discovery**:
   - Click **Explore Movie** on one recommended card (e.g., `The Avengers` or search `The Dark Knight` / `Spider-Man`) to show seamless navigation and cached poster rendering.
5. **Show Code Architecture Briefly** (if asked):
   - Point out `build_model_from_csv()` (CSV fallback + `@st.cache_resource`), `compute_recommendations()`, and `prefetch_posters()` (`ThreadPoolExecutor` + `poster_cache/`).

---

## 3. Top 17 Expected Viva Questions & Crisp Answers

### A. Machine Learning & NLP Concepts

**Q1. What type of recommendation system did you build, and how is it different from Collaborative Filtering?**  
**A:** It is a **Content-Based Filtering** system. Content-based filtering recommends items similar to a target item using metadata features (genres, keywords, cast, director). Collaborative filtering recommends items based on user–item interaction matrices (what similar users rated/watched). Content-based filtering does **not** suffer from the **new-user cold-start problem** because no user rating history is required.

**Q2. Why did you use TF-IDF instead of simple CountVectorizer (Bag of Words)?**  
**A:** `CountVectorizer` treats every word equally by raw frequency, so common genre words like `"action"` or `"drama"` that appear in thousands of movies dominate similarity. **TF-IDF** down-weights words that appear across many movies (via Inverse Document Frequency) and highlights rare, discriminative terms like `"iron man"`, `"christopher nolan"`, `"tony stark"`, or `"gotham"`.

**Q3. Explain the TF-IDF formula.**  
**A:**  
- $\text{TF}(t, d) = \frac{\text{count of term } t \text{ in document } d}{\text{total terms in } d}$  
- $\text{IDF}(t) = \log\left(\frac{N}{1 + \text{df}(t)}\right) + 1$ (where $N$ is total movies and $\text{df}(t)$ is movies containing term $t$)  
- $\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$

**Q4. Why did you use Cosine Similarity instead of Euclidean Distance?**  
**A:** Movie tag descriptions vary in length, and TF-IDF vectors are high-dimensional and sparse. **Euclidean distance** measures magnitude difference and penalizes vectors of different lengths. **Cosine Similarity** measures the cosine of the angle between two vectors:
$$\text{similarity}(A, B) = \frac{A \cdot B}{\|A\|\|B\|}$$
Because TF-IDF vectors are non-negative, similarity scores cleanly lie in $[0, 1]$, independent of tag length.

**Q5. What is the range of Cosine Similarity here, and what do `1.0` and `0.0` mean?**  
**A:** In general, cosine similarity ranges from `-1` to `+1`, but since TF-IDF weights are non-negative ($\ge 0$), our scores range from **`0.0`** (no overlapping terms, 0% match) to **`1.0`** (identical TF-IDF vector, 100% match). In UI display, we exclude the selected movie itself (`position != selected_position`) and multiply by 100 for a percentage match.

**Q6. What does `stop_words='english'` do in `TfidfVectorizer`?**  
**A:** It automatically filters out common English function words (like `"the"`, `"and"`, `"of"`, `"in"`, `"a"`) so they don't pollute the vocabulary or inflate false similarity between unrelated movies.

**Q7. Why did you take only the top 3 actors from `cast` and only the `Director` from `crew`?**  
**A:** In TMDB credits, a movie's `cast` list often contains 30–100 minor/background roles, and `crew` contains dozens of technicians. Including everyone would introduce noise and dilute similarity. Taking the **top 3 billed actors** and the **Director** preserves the strongest creative identity of the film.

**Q8. Why didn't you include the `overview` text directly inside `tags`?**  
**A:** In `Movie_Recommendation_System.ipynb`, `tags` focuses on structured metadata (`genres + keywords + top 3 cast + director`) so strong franchise/thematic signals aren't drowned out by generic plot prose, while `overview` is retained cleanly in the DataFrame to display the movie synopsis in the UI.

---

### B. Dataset & Data Engineering

**Q9. Why do `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` each have 4,803 rows, yet `movie_data.pkl` has 4,809 rows?**  
**A:** Because `raw_movies.merge(raw_credits, on='title')` merges on `title` rather than `id`. A few distinct movies share identical titles across different release years (for example, `Batman` 1989 and `Batman` 1966, `Out of the Blue`, `The Host`), creating Cartesian matches for those shared titles (`4,803` -> `4,809` rows). *(Great bonus observation if asked about data cleaning improvements: merging on `movie_id`/`id` would eliminate duplicate-title cross-joins!)*

**Q10. How are JSON strings in the CSV columns parsed safely?**  
**A:** In the CSV files, `genres`, `keywords`, `cast`, and `crew` are stored as Python-literal list-of-dict strings. In `app.py` (`_parse_names`), `ast.literal_eval()` safely parses the string into Python objects without `eval()` security risks, and `load_movie_metadata()` uses `json.loads()` for genres.

**Q11. How many unique genres exist in the dataset?**  
**A:** There are **20 unique genres** (`Action`, `Adventure`, `Animation`, `Comedy`, `Crime`, `Documentary`, `Drama`, `Family`, `Fantasy`, `Foreign`, `History`, `Horror`, `Music`, `Mystery`, `Romance`, `Science Fiction`, `TV Movie`, `Thriller`, `War`, `Western`).

---

### C. Software Architecture, Performance & Deployment

**Q12. What is the time and space complexity of computing and querying recommendations?**  
**A:**
- **Offline / Startup Precomputation:** Building the $(4809 \times 4809)$ cosine similarity matrix is $O(N^2 \cdot k)$ on sparse TF-IDF vectors (takes ~5.35s on startup in `float32`).
- **Query Time:** Looking up a movie's row `cosine_sim[selected_position]` and sorting 4,808 candidates is $O(N \log N)$ — completing in **under 10 milliseconds** per click!
- **Space:** `(4809, 4809)` in `float64` (`movie_data.pkl`) is ~185 MB; in `float32` (`build_model_from_csv`) it uses only ~92 MB RAM.

**Q13. Why did `movie_data.pkl` (~187 MB) fail normal GitHub upload, and how did you solve it?**  
**A:** GitHub rejects individual files over **100 MB** via standard `git push`. I excluded `movie_data.pkl` in `.gitignore` and implemented `build_model_from_csv()` inside `app.py`. When `movie_data.pkl` is absent in the cloud, `app.py` automatically builds the exact TF-IDF `float32` similarity matrix from `tmdb_5000_movies.csv` (5.7 MB) and `tmdb_5000_credits.csv` (40 MB) with max numerical difference `2.38e-07` and identical top recommendations.

**Q14. What do `@st.cache_resource` and `@st.cache_data` do in Streamlit?**  
**A:** Streamlit reruns `app.py` top-to-bottom on every widget interaction.
- `@st.cache_resource` caches the large global dataset and similarity matrix once across all user sessions without serializing/copying them on every rerun.
- `@st.cache_data` caches the parsed CSV metadata dictionary.

**Q15. How do you display movie posters when `tmdb_5000_movies.csv` doesn't have a `poster_path` column?**  
**A:** `app.py` queries IMDb's keyless public suggestion JSON endpoint (`v3.sg.media-imdb.com`), scores candidates using normalized ASCII title overlap and release-year proximity (`±2` years), downloads thumbnails concurrently using `ThreadPoolExecutor(max_workers=8)`, fits them cleanly to `400×580` (`20:29` aspect ratio) via Pillow (`ImageOps.fit`), and caches them atomically in `poster_cache/`. If no poster matches, it renders a custom styled CSS poster card.

**Q16. Why did you add `ImageOps.fit(image, (400, 580))` when caching posters?**  
**A:** Real movie posters have slightly varying aspect ratios and large file sizes (several MBs). Fitting all posters to `400×580` (`20:29`) keeps page bandwidth tiny and guarantees every card in the 4-column UI grid aligns at the exact same height.

**Q17. What are the main limitations of this project, and how can it be improved in a Major Project?**  
**A:**
- **Limitations:** Content-only (ignores user taste history and popularity bias unless weighted), static dataset up to ~2017 (`tmdb_5000`), and duplicate-title merge quirk (`4,809` vs `4,803`).
- **Future Scope:** Transformer-based semantic embeddings (Sentence-BERT) over full plot synopses, live TMDB API sync for post-2017 films, and deduplicated ID-based dataset merging.

---

## 4. Quick Pre-Viva Verification Commands (If Examiner Asks to Test Locally)

```powershell
# Syntax check
python -m py_compile app.py

# Run locally
python -m streamlit run app.py
```
