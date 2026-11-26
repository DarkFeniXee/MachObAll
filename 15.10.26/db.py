import sqlite3
import time
import pandas as pd

DB_PATH = "movies.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS movies (
            movieId INTEGER PRIMARY KEY,
            title TEXT,
            genres TEXT,
            overview TEXT
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS ratings (
            userId INTEGER,
            movieId INTEGER,
            rating REAL,
            timestamp INTEGER,
            PRIMARY KEY (userId, movieId)
        )
    """)
    conn.commit()

    cursor.execute("SELECT COUNT(*) FROM movies")
    if cursor.fetchone()[0] == 0:
        movies_df = pd.read_csv("movies_clean.csv")
        movies_df.to_sql("movies", conn, if_exists="append", index=False)

    cursor.execute("SELECT COUNT(*) FROM ratings")
    if cursor.fetchone()[0] == 0:
        ratings_df = pd.read_csv("ratings_clean.csv")
        ratings_df.to_sql("ratings", conn, if_exists="append", index=False)

    conn.close()

def add_rating(user_id: int, movie_id: int, rating: float):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO ratings (userId, movieId, rating, timestamp)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(userId, movieId) DO UPDATE SET
            rating = excluded.rating,
            timestamp = excluded.timestamp
    """, (user_id, movie_id, rating, int(time.time())))
    conn.commit()
    conn.close()

def get_data():
    conn = sqlite3.connect(DB_PATH)
    movies = pd.read_sql("SELECT * FROM movies", conn)
    ratings = pd.read_sql("SELECT * FROM ratings", conn)
    conn.close()
    return movies, ratings

if __name__ == "__main__":
    init_db()