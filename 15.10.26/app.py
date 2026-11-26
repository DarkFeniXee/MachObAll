import streamlit as st
import requests
import pandas as pd

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Movie Recommender", layout="wide")
st.title("Рекомендательные системы по фильмам")

try:
    requests.get(f"{API_URL}/docs", timeout=1)
except requests.exceptions.ConnectionError:
    st.error("API недоступен. (uvicorn api:app --reload)")
    st.stop()

tab_pop, tab_item, tab_user, tab_content, tab_rate, tab_help = st.tabs([
    "Топ популярных",
    "Похожие по оценкам",
    "Персональные для пользователя",
    "Похожие по сюжету",
    "Оценить фильм",
    "Справка"
])

with tab_pop:
    st.subheader("Топ-10 популярных фильмов (IMDb)")
    if st.button("Сформировать список", key="btn_pop"):
        res = requests.get(f"{API_URL}/recommend/popular?n=10").json()
        st.dataframe(pd.DataFrame(res), width="stretch")

with tab_item:
    st.subheader("Коллаборативная фильтрация")
    item_query = st.text_input("Примерное название фильма:", value="Toy Story", key="cf_item")
    if st.button("Найти похожие по вкусам зрителей"):
        res = requests.get(f"{API_URL}/recommend/collaborative/item", params={"title": item_query, "n": 10})
        if res.status_code == 200:
            data = res.json()
            st.success(f"Используется фильм: **{data['matched_movie']}**")
            st.dataframe(pd.DataFrame(data["recommendations"]), width="stretch")
        else:
            st.warning(res.json().get("detail", "Ошибка"))

with tab_user:
    st.subheader("Персональные рекомендации")
    user_id = st.number_input("ID Пользователя:", min_value=1, max_value=671, value=1, step=1)
    if st.button("Сформировать персональную ленту"):
        res = requests.get(f"{API_URL}/recommend/collaborative/user/{user_id}", params={"n": 10})
        if res.status_code == 200:
            st.dataframe(pd.DataFrame(res.json()["recommendations"]), width="stretch")
        else:
            st.warning(res.json().get("detail", "Ошибка"))

with tab_content:
    st.subheader("Рекомендации исходя из сюжета")
    content_query = st.text_input("Примерное название фильма:", value="Toy Story", key="content_item")
    if st.button("Сформировать список", key="btn_content"):
        res = requests.get(f"{API_URL}/recommend/content", params={"title": content_query, "n": 10})
        if res.status_code == 200:
            data = res.json()
            st.success(f"Используется фильм: **{data['matched_movie']}**")
            st.dataframe(pd.DataFrame(data["recommendations"]), width="stretch")
        else:
            st.warning(res.json().get("detail", "Ошибка"))

with tab_rate:
    st.subheader("Оценить фильм")
    u_id = st.number_input("User ID:", min_value=1, value=1, step=1)
    m_id = st.number_input("Movie ID:", min_value=1, value=1, step=1)
    val = st.slider("Оценка:", min_value=0.5, max_value=5.0, value=5.0, step=0.5)
    if st.button("Сохранить в БД"):
        payload = {"user_id": u_id, "movie_id": m_id, "rating": val}
        res = requests.post(f"{API_URL}/ratings", json=payload)
        if res.status_code == 200:
            st.success(res.json().get("message"))
        else:
            st.error(res.json().get("detail", "Ошибка"))

with tab_help:
    st.subheader("Справка по API")
    st.markdown(f"""
    Документация OpenAPI в стиле Swagger находится по адресу: [{API_URL}/docs]({API_URL}/docs)
    
    * `GET /recommend/popular`: расчёт рейтинга по формуле Байеса (IMDb).
    * `GET /recommend/collaborative/item`: поиск фильмов со схожим вектором зрительских оценок.
    * `GET /recommend/collaborative/user/{{user_id}}`: персональная выдача на основе вкусов ближайших 20 пользователей.
    * `GET /recommend/content`: расчёт сходства сюжетов через векторизацию описания.
    * `POST /ratings`: сохранение оценки в БД SQLite.
    """)