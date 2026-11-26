import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from db import get_data

class RecEngine:
    def __init__(self):
        self.movies, self.ratings = get_data()
        self._prepare_matrices()

    def _prepare_matrices(self):
        stats = self.ratings.groupby("movieId").agg(
            count_rating=("rating", "count"),
            avg_rating=("rating", "mean")
        ).reset_index()
        
        v = stats["count_rating"]
        r = stats["avg_rating"]
        m = v.quantile(0.9)
        c = r.mean()
        stats["w_score"] = ((v * r) + (m * c)) / (v + m)
        self.popular_df = stats.merge(self.movies, on="movieId").sort_values("w_score", ascending=False)

        self.pivot = self.ratings.pivot_table(index="userId", columns="movieId", values="rating").fillna(0)
        self.user_sparse = csr_matrix(self.pivot.values)
        self.item_sparse = csr_matrix(self.pivot.values).T

        self.knn_item = NearestNeighbors(metric="cosine", algorithm="brute").fit(self.item_sparse)
        self.knn_user = NearestNeighbors(metric="cosine", algorithm="brute").fit(self.user_sparse)

        self.movies["overview"] = self.movies["overview"].fillna("")
        self.tfidf = TfidfVectorizer(stop_words="english", max_features=10000)
        self.tfidf_matrix = self.tfidf.fit_transform(self.movies["overview"])

    def find_movie(self, title_query: str):
        matches = self.movies[self.movies["title"].str.contains(title_query, case=False, na=False)]
        return None if matches.empty else matches.iloc[0]

    def get_top_popular(self, n=10):
        top = self.popular_df.head(n)
        return top[["movieId", "title", "genres", "avg_rating", "count_rating", "w_score"]].to_dict(orient="records")

    def get_item_based(self, title_query: str, n=10):
        target_movie = self.find_movie(title_query)
        if target_movie is None or target_movie["movieId"] not in self.pivot.columns:
            return None, []

        item_idx = self.pivot.columns.get_loc(target_movie["movieId"])
        distances, indices = self.knn_item.kneighbors(self.item_sparse[item_idx], n_neighbors=n+1)

        recs = []
        for dist, idx in zip(distances[0][1:], indices[0][1:]):
            rec_id = self.pivot.columns[idx]
            movie_info = self.movies[self.movies["movieId"] == rec_id].iloc[0]
            recs.append({
                "movieId": int(rec_id),
                "title": movie_info["title"],
                "genres": movie_info["genres"],
                "similarity": round(1 - dist, 4)
            })
        return target_movie["title"], recs

    def get_user_based(self, user_id: int, n=10):
        if user_id not in self.pivot.index:
            return []

        user_idx = self.pivot.index.get_loc(user_id)
        distances, indices = self.knn_user.kneighbors(self.user_sparse[user_idx], n_neighbors=21)

        sim_users = indices[0][1:]
        sim_dists = distances[0][1:]
        weights = 1 / (sim_dists + 1e-9)

        sim_ratings = self.pivot.iloc[sim_users]
        weighted_scores = sim_ratings.T.dot(weights) / weights.sum()

        target_ratings = self.pivot.iloc[user_idx]
        unseen_movies = target_ratings[target_ratings == 0].index
        candidates = weighted_scores.loc[unseen_movies].sort_values(ascending=False).head(n)

        recs = []
        for m_id, score in candidates.items():
            movie_info = self.movies[self.movies["movieId"] == m_id].iloc[0]
            recs.append({
                "movieId": int(m_id),
                "title": movie_info["title"],
                "genres": movie_info["genres"],
                "predicted_score": round(score, 3)
            })
        return recs

    def get_content_based(self, title_query: str, n=10):
        target_movie = self.find_movie(title_query)
        if target_movie is None:
            return None, []

        idx = self.movies[self.movies["movieId"] == target_movie["movieId"]].index[0]
        sim_scores = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).flatten()
        related_indices = sim_scores.argsort()[::-1]

        recs = []
        for i in related_indices[1:n+1]:
            movie_info = self.movies.iloc[i]
            recs.append({
                "movieId": int(movie_info["movieId"]),
                "title": movie_info["title"],
                "genres": movie_info["genres"],
                "similarity": round(float(sim_scores[i]), 4),
                "overview_snippet": movie_info["overview"][:140] + "..."
            })
        return target_movie["title"], recs