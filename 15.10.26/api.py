from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from db import init_db, add_rating
from kernel import RecEngine

app = FastAPI(
    title="Redimantion API",
    description="API рекомендательной системы.",
    version="1.0"
)

init_db()
engine = RecEngine()

class RatingRequest(BaseModel):
    user_id: int
    movie_id: int
    rating: float

@app.get("/recommend/popular", summary="Топ-10 популярных фильмов (IMDb)")
def popular(n: int = 10):
    return engine.get_top_popular(n)

@app.get("/recommend/collaborative/item", summary="Коллаборативная фильтрация")
def collab_item(title: str = Query(..., description="Примерное название фильма"), n: int = 10):
    matched_title, recs = engine.get_item_based(title, n)
    if matched_title is None:
        raise HTTPException(status_code=404, detail=f"Фильм {title} не найден.")
    return {"matched_movie": matched_title, "recommendations": recs}

@app.get("/recommend/collaborative/user/{user_id}", summary="Персональные рекомендации для пользователя")
def collab_user(user_id: int, n: int = 10):
    recs = engine.get_user_based(user_id, n)
    if not recs:
        raise HTTPException(status_code=404, detail=f"Пользователь ID-{user_id} не найден.")
    return {"user_id": user_id, "recommendations": recs}

@app.get("/recommend/content", summary="Контентная фильтрация")
def content(title: str = Query(..., description="Примерное название фильма"), n: int = 10):
    matched_title, recs = engine.get_content_based(title, n)
    if matched_title is None:
        raise HTTPException(status_code=404, detail=f"Фильм {title} не найден.")
    return {"matched_movie": matched_title, "recommendations": recs}

@app.post("/ratings", summary="Оценить фильм")
def rate_movie(req: RatingRequest):
    if not (0.5 <= req.rating <= 5.0):
        raise HTTPException(status_code=400, detail="Оценка должна быть в диапазоне от 0.5 до 5.0")
    add_rating(req.user_id, req.movie_id, req.rating)
    engine._prepare_matrices()
    return {"status": "ok", "message": f"Оценка {req.rating} для фильма ID-{req.movie_id} сохранена."}