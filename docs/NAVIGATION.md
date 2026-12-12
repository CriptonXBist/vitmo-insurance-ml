# Навигация по репозиторию VITMO-Insurance-ML

## 1. Основные директории

| Директория | Назначение |
|---|---|
| Notebooks/ | Исследование данных и моделирование |
| src/ | Переиспользуемый Python-код |
| data/ | Исходные и подготовленные данные |
| results/ | Графики и результаты экспериментов |
| api/ | Исходная реализация Backend |
| frontend/ | Пользовательский интерфейс |
| models/ | Локальные артефакты моделей |
| docs/ | Техническая документация |
| presentation/ | Материалы для защиты |
| .github/workflows/ | Автоматизация проверок |

## 2. Исследовательские ноутбуки

| Файл | Назначение |
|---|---|
| 01_eda.ipynb | EDA и сохранение графиков |
| VITMO_Team.ipynb | Первичная подготовка данных и CatBoost |
| VITMO_Team_m2.ipynb | Пять вариантов Feature Engineering |
| 03_modeling.ipynb | Сравнение базовых моделей и бустингов |
| 04_experiments.ipynb | Оптимизация, полная CV и ансамблирование |

Файлы 02_feature_engineering.ipynb и
05_ui_prototype.ipynb являются заглушками.
Рабочая реализация находится в других файлах проекта.

## 3. Исходный код

| Файл | Назначение |
|---|---|
| src/config.py | Константы и конфигурация проекта |
| src/preprocessing.py | Загрузка и разделение данных |
| src/features.py | Обработка признаков и корреляции |
| src/modeling.py | Модели, CV и логирование экспериментов |
| src/metrics.py | F1-score и подбор порога |

## 4. Данные

- data/raw/ — исходный train.csv.
- data/processed/ — подготовленные Parquet-файлы.
- data/DATA_SETUP.md — инструкция получения данных.

Датасеты не хранятся непосредственно в Git.

## 5. Результаты

### results/eda/

Восемь графиков анализа данных и Feature Engineering.

### results/modeling/

Восемь графиков оценки качества моделей:

- результаты кросс-валидации;
- оптимизация порога;
- матрица ошибок;
- classification report;
- важность признаков;
- сравнение моделей;
- learning curve;
- ROC-AUC.

## 6. Документация

| Файл | Назначение |
|---|---|
| README.md | Общее описание проекта |
| docs/DATA_CARD.md | Описание данных и признаков |
| docs/EXPERIMENTS.md | Реестр экспериментов |
| docs/architecture.md | Архитектура системы |
| docs/RELEASE_CHECKLIST.md | Финальное тестирование |

## 7. Изменения в процессе интеграции

В открытых Pull Request подготовлены:

- app/ — новый Backend для ансамбля;
- app/ml/scorer.py — загрузка и применение модели;
- scripts/export_champion.py — экспорт модели из MLflow;
- frontend/ — React + TypeScript;
- frontend-streamlit/ — Streamlit;
- requirements-serving.txt — зависимости Backend;
- Dockerfile и docker-compose.yml — контейнеризация;
- deploy-backend.yml — автоматизация деплоя.

Эти компоненты включаются в финальную структуру
после объединения соответствующих Pull Request.

Дата актуализации: 11.12.2026.
