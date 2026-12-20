# Система мониторинга ML-модели (Heart Disease + CatBoost + Evidently + Fairlearn + Prometheus)

Практический проект по построению end-to-end системы мониторинга качества, дрифта данных и справедливости (Fairness) модели бинарной классификации заболеваний сердца.

## Соответствие пунктам задания

| Шаг | Требование | Реализация в проекте |
| --- | --- | --- |
| **01** | Взять датасет | **Heart Disease** (`sklearn.datasets.fetch_openml(data_id=43682)` — 1190 клинических наблюдений, 11 признаков включая `age` и `sex`, бинарная цель `target`) — `src/dataset.py` |
| **02** | Обучить модель (CatBoost) | `CatBoostClassifier` (`F1 = 0.903`, `ROC-AUC = 0.943` на тестовой выборке) — `src/pipeline.py`, сохранённая модель `models/catboost_heart.cbm` |
| **03** | Сымитировать дрифт (`age +5 лет` + сдвиг классов) | Имитация перехода от кардиостационара к профилактическому скринингу: сдвиг `age +5 лет`, снижение доли положительного класса `target=1` с `52.9%` до `20.1%`, сопутствующий ковариатный сдвиг -> `F1` падает с `0.903` до `0.616` |
| **04** | Запустить Evidently -> найти дрифт | `DataDriftPreset` + `TargetDriftPreset` + `ClassificationPreset` -> интерактивный отчёт [`reports/evidently_drift_report.html`](reports/evidently_drift_report.html) и JSON-сводка [`reports/drift_summary.json`](reports/drift_summary.json) |
| **05** | Посчитать Fairness по `sex` | `Fairlearn MetricFrame` (`female` vs `male`): `Demographic Parity`, `Equalized Odds`, групповые `F1`, `Recall`, `FPR`, `FNR` -> [`reports/fairness_by_sex.csv`](reports/fairness_by_sex.csv) и график [`reports/fairness_by_sex.png`](reports/fairness_by_sex.png) |
| **06** | Экспортировать `F1` в Prometheus -> настроить алерт | HTTP-экспортер `src/exporter.py` (`:8000/metrics`) + `Prometheus` (`:9090`) + правило `ModelF1ScoreDropped (heart_model_f1_score < 0.78)` в `monitoring/alert_rules.yml` + `Alertmanager` (`:9093`) |

---

## Ключевые результаты

### 1. Деградация качества при дрифте

| Выборка | F1-score | ROC-AUC | Accuracy | Precision | Recall | Доля `target=1` |
| --- | --- | --- | --- | --- | --- | --- |
| **Reference (Val)** | `0.8910` | `0.9290` | `0.8822` | `0.8720` | `0.9108` | `52.86%` |
| **Current Clean (Test)** | `0.9030` | `0.9433` | `0.8926` | `0.8613` | `0.9490` | `52.68%` |
| **Current Drifted (`age +5` + class shift)** | **`0.6162`** | `0.8858` | `0.7617` | `0.4560` | `0.9500` | **`20.13%`** |

![Сравнение распределений при дрифте](reports/drift_comparison.png)

### 2. Детекция дрифта в Evidently
- **Dataset Drift Detected**: `True` (дрифт найден в **9 признаках**, доля `69.23%`).
- **Дрифт по `age`**: обнаружен (`K-S p_value = 0.0178 < 0.05`).
- **Дрифт по `target`**: обнаружен (`Z-test p_value = 0.0000 < 0.05`).
- Полный интерактивный отчёт: [`reports/evidently_drift_report.html`](reports/evidently_drift_report.html).

### 3. Анализ Fairness по признаку `sex`

| Группа (`sex`) | Count | Accuracy | F1-score | Precision | Recall (TPR) | Selection Rate | FPR | FNR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **female** | 49 | `0.8980` | **`0.7059`** | `0.6667` | `0.7500` | `0.1837` | `0.0732` | **`0.2500`** |
| **male** | 249 | `0.8916` | **`0.9137`** | `0.8720` | `0.9597` | `0.6586` | `0.2100` | **`0.0403`** |

- **Demographic Parity Difference**: `0.4750` (ratio `0.2789`)
- **Equalized Odds Difference**: `0.2097`
- **F1 Gap (`female - male`)**: `-0.2079`

> **Клинический инсайт**: при почти равной общей `Accuracy` (~89%), модель в **6 раз чаще пропускает заболевание у женщин** (`FNR = 25%` против `4%` у мужчин), что связано с дисбалансом представленности полов в данных (`23.6%` женщин).

![Fairness по признаку sex](reports/fairness_by_sex.png)

---

## Структура репозитория

```text
heart-disease-monitoring/
├── src/
│   ├── dataset.py              # Загрузка Heart Disease (OpenML ID 43682)
│   ├── pipeline.py             # Обучение CatBoost, дрифт, Evidently, Fairness
│   ├── exporter.py             # Prometheus HTTP-экспортер + веб-панель управления режимом
│   └── build_notebook.py       # Генератор ноутбука
├── notebooks/
│   └── heart_monitoring_demo.ipynb  # Выполненный Jupyter Notebook со всеми шагами и графиками
├── monitoring/
│   ├── prometheus.yml          # Конфиг Prometheus (scrape каждые 5с)
│   ├── alert_rules.yml         # Алерты: ModelF1ScoreDropped, ModelDataDriftDetected, ModelFairnessGapHigh
│   └── alertmanager.yml        # Маршрутизация уведомлений в webhook экспортера
├── reports/                    # Сгенерированные отчёты Evidently, графики и JSON/CSV-сводки
├── data/                       # Reference, clean и drifted выборки
├── models/                     # Обученная модель CatBoost (.cbm)
├── Dockerfile
├── docker-compose.yml
└── DEMO_GUIDE.md               # Сценарий для записи видео или презентации
```

---

## Быстрый запуск

### 1. Прогон ML-пайплайна (Шаги 01–05)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.pipeline
```
После запуска обновятся модель в `models/`, отчёт `reports/evidently_drift_report.html`, графики и таблицы Fairness.

### 2. Запуск стека мониторинга Prometheus + Alertmanager (Шаг 06)
Убедитесь, что запущен Docker Desktop, и выполните:
```bash
docker compose up --build
```
После старта откройте в браузере:
- **Панель экспортера (переключение Baseline / Drift + лента алертов)**: http://localhost:8000
- **Сырые метрики Prometheus**: http://localhost:8000/metrics
- **Prometheus UI (график `heart_model_f1_score`)**: http://localhost:9090/graph
- **Prometheus Alerts (`ModelF1ScoreDropped`)**: http://localhost:9090/alerts
- **Alertmanager**: http://localhost:9093

> Через 35 секунд после запуска (или мгновенно по нажатию красной кнопки на `http://localhost:8000`) экспортер переключается на поток с дрифтом, `heart_model_f1_score` падает ниже `0.78`, и правило `ModelF1ScoreDropped` переходит в статус **FIRING**.

Подробный сценарий демонстрации для видео или презентации см. в [`DEMO_GUIDE.md`](DEMO_GUIDE.md).
