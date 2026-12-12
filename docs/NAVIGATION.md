# Навигация по репозиторию VITMO-Insurance-ML

Данный документ описывает структуру проекта
и назначение его основных компонентов.

## 1. Основные директории

| Директория | Назначение |
|---|---|
| Notebooks/ | Исследование данных и обучение моделей |
| src/ | Переиспользуемый Python-код |
| app/ | Backend приложения |
| app/ml/ | Загрузка и применение обученной модели |
| frontend/ | Пользовательский интерфейс Streamlit |
| scripts/ | Вспомогательные скрипты автоматизации |
| data/ | Структура хранения и подготовки данных |
| models/ | Директория для локальных артефактов моделей |
| results/ | Графики и результаты экспериментов |
| docs/ | Техническая документация |
| presentation/ | Директория для материалов защиты |
| .github/workflows/ | Автоматизация проверок и развёртывания |


## 2. Исследовательские ноутбуки

Все исследовательские ноутбуки расположены
в директории Notebooks/.

| Файл | Назначение |
|---|---|
| 01_eda.ipynb | Исследовательский анализ данных |
| VITMO_Team.ipynb | Первичная подготовка данных и эксперименты CatBoost |
| VITMO_Team_m2.ipynb | Сравнение вариантов Feature Engineering |
| 03_modeling.ipynb | Обучение и сравнение моделей |
| 04_experiments.ipynb | Оптимизация, кросс-валидация и ансамблирование |

Файлы 02_feature_engineering.ipynb и
05_ui_prototype.ipynb являются вспомогательными
заготовками.

Рабочая реализация соответствующих этапов
находится в других компонентах проекта.

## 3. Исследовательский код

| Файл | Назначение |
|---|---|
| src/config.py | Константы и конфигурация проекта |
| src/preprocessing.py | Загрузка и подготовка данных |
| src/features.py | Преобразование и анализ признаков |
| src/modeling.py | Модели, кросс-валидация и логирование экспериментов |
| src/metrics.py | Расчёт метрик и подбор порога |

Директория src/ содержит переиспользуемые компоненты
исследовательского контура.

## 4. Backend

Backend реализован с использованием FastAPI.

| Файл | Назначение |
|---|---|
| app/main.py | HTTP API и обработка запросов |
| app/ml/scorer.py | Подготовка признаков и применение модели |
| requirements-serving.txt | Зависимости Backend |
| Dockerfile | Сборка Docker-образа Backend |

Основные endpoints:

- GET /health;
- POST /predict;
- POST /predict/batch.

Backend использует предварительно обученные модели
и не выполняет обучение при обработке запросов.

## 5. Frontend

Пользовательский интерфейс реализован на Streamlit.

| Файл | Назначение |
|---|---|
| frontend/app.py | Интерфейс и взаимодействие с Backend |
| frontend/favicon.svg | Иконка приложения |
| frontend/requirements.txt | Зависимости Frontend |
| frontend/Dockerfile | Сборка Docker-образа Frontend |

Публичное приложение:

https://vitmo.ddns.net/

Frontend предоставляет форму ввода десяти параметров
клиента и отображает результат прогнозирования.

## 6. MLOps и автоматизация

| Файл | Назначение |
|---|---|
| scripts/export_champion.py | Экспорт Champion-модели из MLflow и Parity Checks |
| .github/workflows/deploy-backend.yml | Сборка и облачное развёртывание Backend и Frontend |
| .github/workflows/check-notebooks.yml | Проверка состояния исследовательских ноутбуков |
| docker-compose.yml | Локальная оркестрация контейнеров |
| Dockerfile | Контейнеризация Backend |
| frontend/Dockerfile | Контейнеризация Frontend |

Для управления моделями используется MLflow Model Registry.

Для развёртывания приложения используются
Yandex Container Registry, Yandex Serverless Containers
и Yandex Compute Cloud.

Директория model_bundle формируется при экспорте
Champion-модели и не хранится непосредственно в Git.

## 7. Данные

| Путь | Назначение |
|---|---|
| data/raw/ | Исходные данные |
| data/processed/ | Подготовленные данные |
| data/DATA_SETUP.md | Инструкция по получению данных |
| docs/DATA_CARD.md | Описание датасета и признаков |

Исходные датасеты и подготовленные массивы данных
не хранятся непосредственно в Git.

Для воспроизведения исследовательских экспериментов
необходимо предварительно подготовить данные
согласно DATA_SETUP.md.

## 8. Результаты исследования

### 8.1. EDA и Feature Engineering

Директория results/eda/.

| Файл | Содержание |
|---|---|
| 01_data_balance.png | Распределение целевой переменной |
| 02_correlation_heatmap.png | Корреляционная матрица |
| 03_top5_features.png | Наиболее значимые корреляции |
| 04_driving_license_analysis.png | Анализ водительских прав |
| 05_feature_engineering_scheme.png | Схема подготовки признаков |
| 06_target_encoding_effect.png | Влияние Target Encoding |
| 07_aggregations_distribution.png | Распределение агрегированных признаков |
| 08_scaling_comparison.png | Сравнение вариантов подготовки признаков |

### 8.2. Моделирование

Директория results/modeling/.

| Файл | Содержание |
|---|---|
| 01_cv_scores.png | Результаты кросс-валидации |
| 02_threshold_optimization.png | Оптимизация порога классификации |
| 03_confusion_matrix.png | Матрица ошибок |
| 04_classification_report.png | Метрики классификации |
| 05_feature_importance.png | Важность признаков |
| 06_baseline_comparison.png | Сравнение моделей |
| 07_learning_curve.png | Кривая обучения |
| 08_roc_auc.png | ROC-кривые и ROC-AUC |

Численные результаты и пояснения представлены
в документе EXPERIMENTS.md.

### 8.3. Демонстрация приложения

Директория results/demo/.

| Файл | Содержание |
|---|---|
| 01_positive_prediction.webp | Положительное предсказание модели |
| 02_negative_prediction.webp | Отрицательное предсказание модели |

Материалы демонстрируют работу развёрнутого
веб-приложения и отображение результатов
бинарной классификации.

## 9. Основные конфигурационные файлы

| Файл | Назначение |
|---|---|
| requirements.txt | Зависимости исследовательского контура |
| requirements-serving.txt | Зависимости сервиса предсказаний |
| frontend/requirements.txt | Зависимости пользовательского интерфейса |
| .gitignore | Исключение локальных файлов и артефактов из Git |
| .streamlit/config.toml | Конфигурация Streamlit в корне репозитория |
| LICENSE | Лицензия проекта |

## 10. Техническая документация

| Документ | Назначение |
|---|---|
| [README.md](../README.md) | Общее описание проекта |
| [DATA_CARD.md](DATA_CARD.md) | Описание данных и признаков |
| [DATA_SETUP.md](../data/DATA_SETUP.md) | Подготовка данных |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Результаты экспериментов |
| [architecture.md](architecture.md) | Архитектура системы |
| NAVIGATION.md | Навигация по репозиторию |
| [TEST_REPORT.md](TEST_REPORT.md) | Результаты функционального и интеграционного тестирования |


## 11. Рекомендуемый порядок знакомства с проектом

### Для преподавателя

1. README.md.
2. docs/architecture.md.
3. docs/EXPERIMENTS.md.
4. results/eda/.
5. results/modeling/.
6. Демонстрация веб-приложения.

### Для Data Engineer и ML Engineer

1. docs/DATA_CARD.md.
2. data/DATA_SETUP.md.
3. Notebooks/.
4. src/.
5. docs/EXPERIMENTS.md.

### Для Backend и MLOps Engineer

1. docs/architecture.md.
2. app/.
3. scripts/export_champion.py.
4. Dockerfile.
5. docker-compose.yml.
6. .github/workflows/deploy-backend.yml.

### Для Frontend Developer

1. docs/architecture.md.
2. frontend/app.py.
3. frontend/requirements.txt.
4. frontend/Dockerfile.
5. app/main.py.

---

Командный учебный проект Университета ИТМО, 2026.
