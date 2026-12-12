# Архитектура VITMO-Insurance-ML

## 1. Контур обучения

```mermaid
flowchart TD
    A[Исходный train.csv] --> B[Разделение данных]
    B --> C[Train: 10 504 798]
    B --> D[Hold-out: 1 000 000]
    C --> E[EDA и Feature Engineering]
    E --> F[StratifiedKFold]
    F --> G[XGBoost и LightGBM]
    G --> H[OOF Blending]
    H --> I[Выбор порога]
    I --> J[Финальная оценка]
    D --> J
```

## 2. Контур предсказания

```mermaid
flowchart LR
    U[Пользователь] --> F[Frontend]
    F --> A[FastAPI]
    A --> P[InsuranceScorer]
    P --> X[XGBoost]
    P --> L[LightGBM]
    X --> B[Blend]
    L --> B
    B --> A
    A --> F
```

Frontend передаёт 10 исходных параметров клиента.

Backend выполняет подготовку входных данных,
применяет модели ансамбля и возвращает вероятность
положительного класса.

## 3. Ансамбль

Лучший задокументированный эксперимент:

P = 0.45 * P_XGBoost + 0.55 * P_LightGBM.

Порог классификации: 0.2455.

Фактические веса и порог развёрнутой модели
определяются файлом manifest.json.

## 4. Контракт целевого API

| Метод | Endpoint | Назначение |
|---|---|---|
| GET | /health | Состояние и версия модели |
| POST | /predict | Одиночное предсказание |
| POST | /predict/batch | Пакетное предсказание |

Ответ API предусматривает:

- model_name;
- model_version;
- threshold;
- prediction;
- probability.

## 5. Контур MLOps

Планируемая схема автоматизации:

```mermaid
flowchart TD
    A[Обученная модель] --> B[MLflow Model Registry]
    B --> C[Champion alias]
    C --> D[GitHub Actions]
    D --> E[Export champion]
    E --> F[Parity checks]
    F --> G[Docker image]
    G --> H[Yandex Container Registry]
    H --> I[Yandex Cloud Serverless Container]
```

В deploy-backend.yml предусматривается автоматический
экспорт модели из MLflow, проверка совместимости
предсказаний, сборка образа и развёртывание Backend.

## 6. Компоненты системы

| Компонент | Технология |
|---|---|
| Data Engineering | Pandas, NumPy |
| ML | Scikit-learn, XGBoost, LightGBM |
| Optimization | Optuna |
| Backend | FastAPI |
| Frontend | React / Streamlit |
| Model Registry | MLflow |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Cloud | Yandex Cloud |

## 7. Статус архитектуры

Исследовательский контур реализован.

Контур развёртывания описан на основе открытых PR
и требует итоговой проверки.

Окончательный вариант Frontend и конфигурация
Docker фиксируются после интеграции.
