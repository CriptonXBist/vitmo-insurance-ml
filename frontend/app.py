import os
import time

import requests
import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="VITMO — прогноз страхования",
    page_icon=Path(__file__).with_name("favicon.svg"),
    layout="wide",
    initial_sidebar_state="collapsed",
)

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
METADATA_TOKEN_URL = (
    "http://169.254.169.254/computeMetadata/v1/instance/service-accounts/default/token"
)
_iam_cache = {"token": None, "expires_at": 0.0}

def get_api_headers() -> dict[str, str]:
    # Skip IAM auth during local docker-compose development
    if "containers.yandexcloud.net" not in API_URL:
        return {}

    now = time.monotonic()
    if _iam_cache["token"] and now < _iam_cache["expires_at"]:
        return {"Authorization": f"Bearer {_iam_cache['token']}"}

    resp = requests.get(
        METADATA_TOKEN_URL,
        headers={"Metadata-Flavor": "Google"},
        timeout=3,
    )
    resp.raise_for_status()
    data = resp.json()

    _iam_cache["token"] = data["access_token"]
    # Refresh 5 minutes before the ~12h expiry
    _iam_cache["expires_at"] = now + max(data.get("expires_in", 3600) - 300, 60)
    return {"Authorization": f"Bearer {_iam_cache['token']}"}

st.markdown(
    """
    <style>
    :root {
        --ink: #172a3a;
        --muted: #71818a;
        --teal: #087e83;
        --line: #e1e8e7;
        --paper: #f5f8f7;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 2% 2%, rgba(162, 222, 209, .13), transparent 34rem),
            var(--paper);
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"],
    [data-testid="stHeaderActionElements"] { display: none; }
    .block-container {
        max-width: 1160px;
        padding: 1.1rem 2rem 3rem;
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 11px;
        margin: .2rem 0 2rem;
    }
    .brand-mark {
        width: 38px;
        height: 38px;
        display: grid;
        place-items: center;
        border-radius: 13px;
        background: var(--teal);
        color: #fff;
        font-size: 19px;
        font-weight: 700;
        box-shadow: 0 6px 15px rgba(8, 126, 131, .17);
    }
    .brand-name {
        color: var(--ink);
        font-size: 15px;
        font-weight: 800;
        letter-spacing: .16em;
        line-height: 1.2;
    }
    .brand-caption {
        margin-top: 3px;
        color: var(--muted);
        font-size: 9px;
        letter-spacing: .08em;
        text-transform: uppercase;
    }
    .hero { margin: .5rem 0 1.65rem; }
    .eyebrow {
        margin-bottom: .85rem;
        color: var(--teal);
        font-size: .67rem;
        font-weight: 800;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .hero h1 {
        max-width: 760px;
        margin: 0;
        color: var(--ink);
        font-family: "Segoe UI", Arial, sans-serif;
        font-size: clamp(2.4rem, 5vw, 3.8rem);
        font-weight: 750;
        letter-spacing: -.055em;
        line-height: 1.04;
    }
    .hero-copy {
        margin: .9rem 0 0;
        color: var(--muted);
        font-size: .9rem;
        line-height: 1.65;
    }
    [data-testid="stForm"] {
        padding: 1.2rem 1.35rem 1rem;
        border: 1px solid var(--line);
        border-radius: 21px;
        background: rgba(255, 255, 255, .94);
        box-shadow: 0 16px 42px rgba(31, 62, 69, .055);
    }
    .form-title {
        margin: 0 0 1.3rem;
        color: var(--ink);
        font-size: 1.05rem;
        font-weight: 650;
    }
    .form-section {
        margin: .8rem 0 .45rem;
        color: var(--teal);
        font-size: .64rem;
        font-weight: 800;
        letter-spacing: .13em;
        text-transform: uppercase;
    }
    [data-testid="stWidgetLabel"] p {
        color: #40545e;
        font-size: .72rem;
        font-weight: 600;
    }
    [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] [role="combobox"] {
        min-height: 2.45rem;
        border-color: #d7e0df;
        border-radius: 9px;
        background-color: #fbfcfc;
        color: var(--ink) !important;
        font-size: .78rem;
    }
    [data-testid="stNumberInput"] input {
        -webkit-text-fill-color: var(--ink);
    }
    [data-testid="stNumberInput"] input:focus {
        border-color: var(--teal);
        box-shadow: 0 0 0 3px rgba(8, 126, 131, .1);
    }
    [data-testid="stRadio"] label,
    [data-testid="stCheckbox"] label {
        color: #344a55;
        font-size: .74rem;
    }
    [data-testid="stRadio"] [role="radiogroup"] {
        gap: .35rem .7rem;
    }
    [data-testid="stFormSubmitButton"] button {
        min-height: 2.7rem;
        padding: 0 1rem;
        border: 0;
        border-radius: 10px;
        background: var(--teal);
        color: #fff;
        font-size: .76rem;
        font-weight: 700;
        box-shadow: 0 6px 14px rgba(8, 126, 131, .15);
        transition: .16s ease;
    }
    [data-testid="stFormSubmitButton"] button:hover {
        background: #06676c;
        color: white;
        transform: translateY(-1px);
    }
    .info-card {
        min-height: 266px;
        position: relative;
        overflow: hidden;
        padding: 1.5rem 1.35rem;
        border-radius: 21px;
        background:
            radial-gradient(circle at 95% 100%, rgba(105, 163, 145, .19), transparent 33%),
            #193d49;
        color: #edf5f4;
        box-shadow: 0 16px 36px rgba(25, 61, 73, .13);
    }
    .info-card::after {
        position: absolute;
        right: -49px;
        bottom: -96px;
        width: 180px;
        height: 180px;
        border: 1px solid rgba(198, 226, 218, .2);
        border-radius: 50%;
        box-shadow: 0 0 0 18px rgba(198, 226, 218, .035),
                    0 0 0 42px rgba(198, 226, 218, .03);
        content: "";
    }
    .info-card h2 {
        position: relative;
        z-index: 1;
        margin: 0 0 1rem;
        color: #fff;
        font-size: 1.12rem;
        font-weight: 700;
    }
    .info-card p {
        position: relative;
        z-index: 1;
        margin: 0 0 .8rem;
        color: #d1e0e1;
        font-size: .76rem;
        line-height: 1.65;
    }
    .info-pill {
        position: relative;
        z-index: 1;
        display: inline-block;
        margin-top: .6rem;
        padding: .42rem .65rem;
        border: 1px solid rgba(218, 238, 232, .32);
        border-radius: 999px;
        color: #e1efeb;
        font-size: .65rem;
    }
    .result-card {
        display: flex;
        align-items: center;
        gap: 13px;
        margin-top: 1rem;
        padding: .95rem 1.1rem;
        border: 1px solid #cfe5db;
        border-radius: 14px;
        background: #f0f7f2;
    }
    .result-icon {
        width: 40px;
        height: 40px;
        flex: 0 0 40px;
        display: grid;
        place-items: center;
        border-radius: 12px;
        background: #dcefe4;
        color: var(--teal);
        font-size: 1.1rem;
    }
    .result-label { color: #526a62; font-size: .72rem; }
    .result-value {
        margin-top: 2px;
        color: #126f67;
        font-size: 1.65rem;
        font-weight: 800;
        letter-spacing: -.04em;
    }
    .disclaimer {
        margin: .65rem 0 0;
        color: #788780;
        font-size: .68rem;
        line-height: 1.55;
    }
    .footer {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        margin-top: 1.8rem;
        padding-top: .85rem;
        border-top: 1px solid var(--line);
        color: #7e8d90;
        font-size: .65rem;
    }
    @media (max-width: 700px) {
        .block-container { padding: .8rem 1rem 2rem; }
        .brand { margin-bottom: 1.5rem; }
        .hero { margin-bottom: 1.2rem; }
        .hero h1 { font-size: clamp(2rem, 9vw, 3rem); }
        [data-testid="stForm"] { padding: 1rem .9rem; border-radius: 16px; }
        .info-card { min-height: 220px; margin-top: .8rem; }
        .footer { flex-direction: column; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            scroll-behavior: auto !important;
            animation-duration: .01ms !important;
            transition-duration: .01ms !important;
        }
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
            <div class="brand-caption">Страхование · прогноз</div>
        </div>
    </div>
    <section class="hero">
        <div class="eyebrow">Персональная оценка</div>
        <h1>Узнайте вероятность<br>покупки страховки</h1>
        <p class="hero-copy">
            Пара параметров клиента — и модель оценит вероятность отклика.
        </p>
    </section>
    """,
    unsafe_allow_html=True,
)

form_column, info_column = st.columns([1.8, 0.9], gap="large")

with form_column:
    with st.form("prediction"):
        st.markdown('<div class="form-title">Параметры клиента</div>', unsafe_allow_html=True)
        st.markdown('<div class="form-section">Основное</div>', unsafe_allow_html=True)
        age_col, premium_col = st.columns(2)
        with age_col:
            age = st.number_input("Возраст", min_value=18, max_value=100, value=35)
        with premium_col:
            annual_premium = st.number_input("Годовой страховой взнос", min_value=0, value=30000)

        st.markdown('<div class="form-section">История и автомобиль</div>', unsafe_allow_html=True)
        insured_col, vehicle_age_col = st.columns(2)
        with insured_col:
            previously_insured_label = st.radio(
                "Была страховка ранее?", ["Нет", "Да"], horizontal=True, index=0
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
                "Были повреждения автомобиля?", ["Нет", "Да"], horizontal=True, index=1
            )
        with gender_col:
            gender_label = st.radio(
                "Пол", ["Женщина", "Мужчина"], horizontal=True, index=0
            )

        driving_license_checked = st.checkbox(
            "У меня есть действующие водительские права", value=True
        )

        st.markdown('<div class="form-section">Данные обслуживания</div>', unsafe_allow_html=True)
        tenure_col, region_col, channel_col = st.columns(3)
        with tenure_col:
            vintage = st.number_input("Стаж клиента, дней", min_value=0, value=200)
        with region_col:
            region_code = st.number_input("Код региона", min_value=0, value=28)
        with channel_col:
            policy_sales_channel = st.number_input("Код канала продаж", min_value=0, value=26)

        submitted = st.form_submit_button("Рассчитать вероятность")

with info_column:
    st.markdown(
        """
        <div class="info-card">
            <h2>Просто и прозрачно</h2>
            <p>
                Выберите подходящие параметры. Категории сразу видны на экране —
                без скрытых списков.
            </p>
            <p>
                Параметры передаются сервису, чтобы оценить вероятность
                страхового отклика.
            </p>
            <span class="info-pill">Занимает меньше минуты</span>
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
        with st.spinner("Рассчитываем вероятность…"):
            response = requests.post(f"{API_URL}/predict", json=payload, headers=get_api_headers(), timeout=30)
        response.raise_for_status()
        result = response.json()
        probability = result.get("probability")
        verdict = result.get("prediction")

        if not isinstance(probability, (int, float)) or not 0 <= probability <= 1 or not isinstance(verdict, int) or not verdict in (0, 1):
            st.error("Сервис вернул некорректный формат прогноза.")
        else:
            if verdict == 1:
                text = "вероятно, купит"
            elif verdict == 0:
                text = "вероятно, не купит"
            st.markdown(
                f"""
                <div class="result-card" role="status">
                    <div class="result-icon">↗</div>
                    <div>
                        <div class="result-label">Вероятность отклика по оценке модели</div>
                        <div class="result-value">{probability:.1%}</div>
                        <div class="result-label">Вердикт:</div>
                        <div class="result-value">{text}</div
                    </div>
                </div>
                <p class="disclaimer">
                    Оценка модели является ориентиром и не гарантирует покупку страховки.
                </p>
                """,
                unsafe_allow_html=True,
            )
    except requests.HTTPError as exc:
        detail = str(exc)
        if exc.response is not None:
            try:
                body = exc.response.json()
                if isinstance(body, dict):
                    detail = body.get("detail", detail)
            except ValueError:
                detail = exc.response.text or detail
        st.error(f"Ошибка сервиса: {detail}")
    except requests.RequestException as exc:
        st.error(f"Не удалось связаться с API ({API_URL}): {exc}")
    except ValueError:
        st.error("Сервис вернул ответ, который не удалось прочитать.")

st.markdown(
    """
    <div class="footer">
        <span>VITMO · Инструмент поддержки решений</span>
        <span>Результат зависит от используемой модели и входных данных</span>
    </div>
    """,
    unsafe_allow_html=True,
)
