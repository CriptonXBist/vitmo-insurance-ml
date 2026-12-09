import os
from pathlib import Path

import requests
import streamlit as st

st.set_page_config(
    page_title="Предсказание покупки страховки",
    page_icon="🚗",
    layout="centered",
)

API_URL = os.getenv("API_URL", "http://localhost:8000")
PAGE_ICON = Path(__file__).with_name("favicon.svg")


st.set_page_config(
    page_title="VITMO — прогноз страхования",
    page_icon=str(PAGE_ICON),
    layout="wide",
    initial_sidebar_state="collapsed",
)


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #172a3a;
        --muted: #647789;
        --teal: #087e83;
        --teal-dark: #06676c;
        --line: #e2e9e9;
        --paper: #f5f8f7;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 2% 2%, rgba(162, 222, 209, .28), transparent 34rem),
            radial-gradient(ellipse at 96% 28%, rgba(231, 207, 159, .20), transparent 31rem),
            var(--paper);
        color: var(--ink);
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none; }
    .block-container {
        max-width: 1180px;
        padding: 2.2rem 2rem 4rem;
    }
    h1, h2, h3, [data-testid="stMetricValue"] {
        font-family: 'Manrope', sans-serif !important;
        color: var(--ink);
        letter-spacing: -.035em;
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 2rem;
    }
    .brand-mark {
        display: grid;
        place-items: center;
        width: 44px;
        height: 44px;
        border-radius: 15px;
        background: var(--teal);
        color: white;
        font-size: 23px;
        box-shadow: 0 8px 18px rgba(8, 126, 131, .2);
    }
    .brand-name {
        color: var(--ink);
        font: 800 17px 'Manrope', sans-serif;
        letter-spacing: .12em;
    }
    .brand-note {
        color: var(--muted);
        font-size: 11px;
        letter-spacing: .04em;
    }
    .hero {
        margin: 0 0 1.8rem;
    }
    .eyebrow {
        color: var(--teal);
        font-size: 11px;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: .45rem;
    }
    .hero h1 {
        font-size: clamp(2rem, 4vw, 3.2rem);
        line-height: 1.08;
        margin: 0;
    }
    .hero p {
        color: var(--muted);
        font-size: 1rem;
        margin: .8rem 0 0;
    }
    [data-testid="stForm"] {
        background: rgba(255, 255, 255, .88);
        border: 1px solid rgba(220, 231, 229, .9);
        border-radius: 24px;
        padding: 1.6rem 1.8rem 1.4rem;
        box-shadow: 0 18px 50px rgba(31, 62, 69, .07);
    }
    [data-testid="stForm"] h3 {
        font-size: 1.18rem;
        margin: .1rem 0 .1rem;
    }
    [data-testid="stWidgetLabel"] p {
        color: #435969;
        font-size: .88rem;
        font-weight: 600;
    }
    [data-testid="stNumberInput"] input {
        background: #f8faf9;
        border-radius: 12px;
        border-color: var(--line);
    }
    [data-testid="stRadio"] [role="radiogroup"] {
        gap: .45rem;
    }
    [data-testid="stRadio"] label[data-baseweb="radio"] {
        background: #f5f8f7;
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: .38rem .72rem;
        min-height: 40px;
        transition: .15s ease;
    }
    [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
        background: #e4f3f0;
        border-color: #7abdb5;
    }
    [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
        display: none;
    }
    [data-testid="stCheckbox"] label {
        background: #f2f8f6;
        border: 1px solid #dcebe6;
        border-radius: 13px;
        padding: .65rem .8rem;
    }
    [data-testid="stCheckbox"] p {
        color: var(--ink);
        font-weight: 600;
    }
    .section-label {
        color: var(--teal);
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin: 1rem 0 .2rem;
    }
    .side-card {
        background: #183c48;
        border-radius: 24px;
        color: #e8f3f0;
        padding: 1.6rem;
        min-height: 280px;
        position: relative;
        overflow: hidden;
    }
    .side-card:after {
        content: "";
        position: absolute;
        width: 190px;
        height: 190px;
        border: 1px solid rgba(190, 229, 217, .2);
        border-radius: 50%;
        right: -72px;
        bottom: -95px;
        box-shadow: 0 0 0 22px rgba(190, 229, 217, .04), 0 0 0 48px rgba(190, 229, 217, .035);
    }
    .side-card h3 {
        color: white;
        font-size: 1.3rem;
        margin: 0 0 .65rem;
    }
    .side-card p {
        color: #c3d9d7;
        font-size: .93rem;
        line-height: 1.65;
    }
    .side-pill {
        display: inline-block;
        margin-top: 1rem;
        border: 1px solid rgba(212, 239, 230, .3);
        border-radius: 999px;
        color: #d7eee7;
        padding: .38rem .72rem;
        font-size: .75rem;
    }
    [data-testid="stFormSubmitButton"] button {
        min-height: 48px;
        width: 100%;
        border: 0;
        border-radius: 13px;
        background: var(--teal);
        color: white;
        font-weight: 700;
        box-shadow: 0 8px 18px rgba(8, 126, 131, .18);
        transition: .15s ease;
    }
    [data-testid="stFormSubmitButton"] button:hover {
        background: var(--teal-dark);
        color: white;
        transform: translateY(-1px);
    }
    .result-card {
        margin-top: 1rem;
        padding: 1.4rem 1.6rem;
        border-radius: 20px;
        border: 1px solid #cde7df;
        background: linear-gradient(120deg, #e8f6f0, #f8fbf8);
    }
    .result-label {
        color: #42665f;
        font-size: .82rem;
        font-weight: 600;
    }
    .result-value {
        color: #126f67;
        font: 800 2.2rem 'Manrope', sans-serif;
        letter-spacing: -.04em;
        margin-top: .15rem;
    }
    @media (max-width: 700px) {
        .block-container { padding: 1.4rem 1rem 2.5rem; }
        [data-testid="stForm"] { padding: 1.2rem 1rem; border-radius: 18px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="brand">
        <div class="brand-mark">↗</div>
        <div>
            <div class="brand-name">VITMO</div>
            <div class="brand-note">СТРАХОВАНИЕ · ПРОГНОЗ</div>
        </div>
    </div>
    <div class="hero">
        <div class="eyebrow">Персональная оценка</div>
        <h1>Узнайте вероятность<br>покупки страховки</h1>
        <p>Пара параметров клиента — и модель оценит вероятность отклика.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

form_column, info_column = st.columns([1.7, 0.9], gap="large")

with form_column:
    with st.form("prediction"):
        st.subheader("Параметры клиента")
        st.markdown('<div class="section-label">Основное</div>', unsafe_allow_html=True)
        age_col, premium_col = st.columns(2)
        with age_col:
            age = st.number_input("Возраст", min_value=18, max_value=100, value=35)
        with premium_col:
            annual_premium = st.number_input(
                "Годовой страховой взнос",
                min_value=0,
                value=30000,
            )

        st.markdown(
            '<div class="section-label">История и автомобиль</div>',
            unsafe_allow_html=True,
        )
        insured_col, vehicle_age_col = st.columns(2)
        with insured_col:
            previously_insured_label = st.radio(
                "Была страховка ранее?",
                ["Нет", "Да"],
                horizontal=True,
                index=0,
            )
        with vehicle_age_col:
            vehicle_age_label = st.radio(
                "Возраст автомобиля",
                ["Меньше года", "От 1 до 2 лет", "Более 2 лет"],
                horizontal=True,
                index=1,
            )

        damage_col, gender_col = st.columns(2)
        with damage_col:
            vehicle_damage_label = st.radio(
                "Были повреждения автомобиля?",
                ["Нет", "Да"],
                horizontal=True,
                index=1,
            )
        with gender_col:
            gender_label = st.radio(
                "Пол",
                ["Женщина", "Мужчина"],
                horizontal=True,
                index=0,
            )

        driving_license_checked = st.checkbox(
            "У меня есть действующие водительские права",
            value=True,
        )

        st.markdown(
            '<div class="section-label">Данные обслуживания</div>',
            unsafe_allow_html=True,
        )
        tenure_col, region_col, channel_col = st.columns(3)
        with tenure_col:
            vintage = st.number_input("Стаж клиента, дней", min_value=0, value=200)
        with region_col:
            region_code = st.number_input("Код региона", min_value=0, value=28)
        with channel_col:
            policy_sales_channel = st.number_input(
                "Код канала продаж",
                min_value=0,
                value=26,
            )

        submitted = st.form_submit_button("Рассчитать вероятность")

with info_column:
    st.markdown(
        """
        <div class="side-card">
            <h3>Просто и прозрачно</h3>
            <p>Выберите подходящие параметры. Категории сразу видны на экране — без скрытых списков.</p>
            <p>Параметры передаются сервису, чтобы оценить вероятность страхового отклика.</p>
            <span class="side-pill">Занимает меньше минуты</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

if submitted:
    payload = {
        "Age": age,
        "Previously_Insured": int(previously_insured_label == "Да"),
        "Annual_Premium": annual_premium,
        "Vintage": vintage,
        "Region_Code": region_code,
        "Policy_Sales_Channel": policy_sales_channel,
        "Vehicle_Age": {
            "Меньше года": "< 1 Year",
            "От 1 до 2 лет": "1-2 Year",
            "Более 2 лет": "> 2 Years",
        }[vehicle_age_label],
        "Vehicle_Damage": "Yes" if vehicle_damage_label == "Да" else "No",
        "Gender": "Male" if gender_label == "Мужчина" else "Female",
        "Driving_License": int(driving_license_checked),
    }

    try:
        with st.spinner("Рассчитываем прогноз…"):
            response = requests.post(
                f"{API_URL.rstrip('/')}/predict",
                json=payload,
                timeout=10,
            )
        response.raise_for_status()
        result = response.json()
        probability = result.get("probability")

        if not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
            st.error("Сервис вернул некорректный формат прогноза.")
        else:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Вероятность покупки страховки</div>
                    <div class="result-value">{probability:.1%}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    except requests.HTTPError as exc:
        detail = str(exc)
        if exc.response is not None:
            try:
                detail = exc.response.json().get("detail", detail)
            except ValueError:
                detail = exc.response.text or detail
        st.error(f"Ошибка сервиса: {detail}")
    except requests.RequestException as exc:
        st.error(f"Не удалось получить прогноз от сервиса: {exc}")
    except ValueError:
        st.error("Сервис вернул ответ, который не удалось прочитать.")