# CineMatch — Viva Questions & Answers (Thesis & PPT)

**Student:** Sanket Maurya | **Project:** CineMatch Movie Recommendation System  
**Live Link:** https://cinematch-movie-recommender-f9tyz3tpwyn9e7urghmapk.streamlit.app/

## 1-Minute Opening Pitch (Say This First)
> "Good morning Sir/Ma'am. My minor project is **CineMatch**, a simple Content-Based Movie Recommendation System built with Python, Scikit-Learn, and Streamlit. It covers 4,809 movies across 20 genres from the TMDB dataset. For each movie, I combined its genres, keywords, top 3 actors, and director into clean tags, converted them into numbers using TF-IDF, and used Cosine Similarity to rank the closest matches in milliseconds. The website shows real movie posters, puts the search and genre filter cleanly at the top, and is deployed live online so it even opens on a mobile phone."

---

## Part A: Questions from PPT Slides 1–3 & Thesis Chapters 1–4 (Idea & Data)
1. **What does your project do in one simple sentence?**  
   When you select any movie, CineMatch immediately finds and shows similar movies with real posters and match percentages—without needing login or watch history.
2. **What type of recommendation system is this?**  
   A **Content-Based Filtering** system, because it compares the movie's own details (genres, keywords, actors, director) instead of tracking user accounts.
3. **How is Content-Based Filtering different from Collaborative Filtering?**  
   Collaborative Filtering needs ratings from many users, so it fails for brand-new visitors (the Cold-Start problem). Content-Based Filtering works right away on the first click with zero user history.
4. **Which dataset did you use and how many movies are in it?**  
   TMDB 5000 (`tmdb_5000_movies.csv` + `tmdb_5000_credits.csv`, 4,803 rows each). After merging on `title`, there are **4,809 movies** across **20 genres**.
5. **Why did 4,803 rows become 4,809 rows after merging?**  
   A few movies from different years share the same title (like *Batman* 1989 and *Batman* 1966). Merging on `title` pairs them across both files, creating 6 extra rows.
6. **Why did you keep only the Top 3 actors and the Director?**  
   Credits lists have 50+ minor/background actors and crew. Keeping just the top 3 lead stars and the director keeps the strongest identity without noisy words.
7. **How did you clean the messy JSON strings in the CSV columns?**  
   Inside `_parse_names()`, `ast.literal_eval()` safely parses each text list and extracts only the `"name"` values.

## Part B: Questions from PPT Slide 4 & Thesis Chapter 5 (ML Math)
8. **What is TF-IDF in simple words?**  
   TF-IDF turns words into numbers, giving smaller weight to very common words (like *action*) and higher weight to rare special words (like *tony stark*, *gotham*, *jon favreau*).
9. **Why TF-IDF instead of simple word counting (`CountVectorizer`)?**  
   Simple counting treats all words equally so common genres dominate. TF-IDF reduces common-word noise so actors, directors, and unique themes stand out.
10. **What does `stop_words='english'` do?**  
    Removes common English filler words (*the, and, of, in*) so they don't create false similarity.
11. **What is Cosine Similarity and what is its range here?**  
    It measures the angle between two movie vectors. Since TF-IDF numbers are non-negative, scores lie between **0 (0% match)** and **1 (100% match)**.
12. **Why Cosine Similarity instead of Euclidean Distance?**  
    Cosine Similarity compares direction/angle rather than vector length, so movies with short or long tag lists compare fairly.

## Part C: Questions from PPT Slides 5–7 & Thesis Chapters 6–8 (Code & Outputs)
13. **Why put the Genre Filter at the top, and what happens when you pick a genre like "Comedy"?**  
    It keeps the page clean and easy to use. When you pick a genre like *Comedy*, `on_genre_change()` clears unrelated titles (like *Avatar*), `get_genre_positions()` filters the search box to only *Comedy* movies (1,723 films), and `get_popular_movies()` shows popular Comedy titles right away even without typing a movie name.
14. **How do you show real movie posters when the CSV has no `poster_path` column?**  
    `_fetch_and_cache_poster()` queries IMDb's public JSON endpoint (`v3.sg.media-imdb.com`), matches title and year, resizes to `400×580` with Pillow, and saves inside `poster_cache/`.
15. **Why resize posters to `400×580` and fetch with 8 threads?**  
    8 threads make loading fast, and `400×580` ensures all 4 cards per row line up at the exact same height.
16. **Why did Iron Man match Avengers and The Dark Knight match Batman Begins?**  
    *Iron Man* shares Tony Stark, Marvel tags, and Robert Downey Jr. with *Iron Man 2* (62.4%), *Iron Man 3* (55.2%), and *The Avengers* (46.9%). *The Dark Knight* shares director Christopher Nolan and Christian Bale with *Batman Begins* (47.5%) and *The Dark Knight Rises* (44.7%).

## Part D: Questions from PPT Slide 8 & Thesis Chapters 9–12 (Testing & Phone Hosting)
17. **Why didn't you push `movie_data.pkl` (187 MB) to GitHub?**  
    GitHub rejects files over 100 MB. So `.gitignore` skips it, and `build_model_from_csv()` automatically builds the `float32` similarity matrix from the CSVs in ~5.35s (`max_diff = 2.38e-07`).
18. **What does `@st.cache_resource` do?**  
    Keeps the dataset and similarity matrix loaded once in memory across clicks so searches run in under 10 ms.
19. **Can you open your project on your phone when your laptop is off?**  
    Yes — it is hosted 24/7 on Streamlit Community Cloud using our GitHub repo and `requirements.txt`.
20. **What are the limitations and future improvements?**  
    Dataset ends around 2017 and merges on `title` (6 duplicate rows). Future upgrades: merge by movie ID, fetch newer movies via live TMDB API, and use sentence embeddings over plot summaries.
