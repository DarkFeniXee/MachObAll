import requests
import streamlit as st
import altair as alt

st.title("Определение времени года")

col1, col2 = st.columns([1, 2], vertical_alignment="center")
col1.write("Выберите фотографию:")
uploaded_file = col2.file_uploader(
    "Фото",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

if uploaded_file is not None:
    _, center_col, _ = st.columns([5, 6, 5])
    center_col.image(uploaded_file, width=250)

    results = requests.post(
        "http://127.0.0.1:8000/predict",
        files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
    ).json()

    rows = [{"Время года": k, "Вероятность": v} for item in results for k, v in item.items()]
    chart = (
        alt.Chart(alt.Data(values=rows))
        .mark_bar()
        .encode(
            x=alt.X("Вероятность:Q", title="Вероятность, %"),
            y=alt.Y("Время года:N", sort="-x", title="Время года"),
        )
        .properties(height=300)
    )
    st.altair_chart(chart, use_container_width=True)