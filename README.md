# Система мониторинга ML-модели (Heart Disease + CatBoost + Evidently + Fairlearn + Prometheus)

Практический проект по построению системы мониторинга качества, дрифта данных и справедливости (Fairness) модели классификации заболеваний сердца.

## Соответствие пунктам задания

| Шаг | Требование | Реализация |
| --- | --- | --- |
| **01** | Взять датасет | **Heart Disease** (`fetch_openml(data_id=43682)` — 1190 наблюдений, признаки `age`, `sex` и кардиологические показатели) — `src/data.py` |
| **02** | Обучить модель (CatBoost) | `CatBoostClassifier` (`F1 = 0.903`, `ROC-AUC = 0.943` на тесте) — `src/train.py`, модель `models/catboost_heart.cbm` |
| **03** | Сымитировать дрифт (`age +5 лет` + сдвиг классов) | Сдвиг возраста `age +5 лет`, снижение доли `target=1` с `52.9%` до `20.1%`, сопутствующий ковариатный сдвиг -> `F1` падает с `0.903` до `0.596` |
| **04** | Запустить Evidently -> найти дрифт | `DataDriftPreset` + `TargetDriftPreset` + `ClassificationPreset` -> [`reports/evidently_drift_report.html`](reports/evidently_drift_report.html) и [`reports/drift_summary.json`](reports/drift_summary.json) |
| **05** | Посчитать Fairness по `sex` | `Fairlearn MetricFrame` (`female` vs `male`) -> [`reports/fairness_by_sex.csv`](reports/fairness_by_sex.csv) и [`reports/fairness_by_sex.png`](reports/fairness_by_sex.png) |
| **06** | Экспортировать `F1` в Prometheus -> настроить алерт | Экспортер `src/exporter.py` (`:8000/metrics`) + `Prometheus` (`:9090`) + правило `ModelF1ScoreDropped (heart_model_f1_score < 0.78)` + `Alertmanager` (`:9093`) |

---

## Результаты

### Деградация качества при дрифте

| Выборка | F1-score | ROC-AUC | Accuracy | Precision | Recall | Доля `target=1` |
| --- | --- | --- | --- | --- | --- | --- |
| **Reference (Val)** | `0.8847` | `0.9255` | `0.8754` | `0.8659` | `0.9045` | `52.86%` |
| **Current Clean (Test)** | `0.9030` | `0.9429` | `0.8926` | `0.8613` | `0.9490` | `52.68%` |
| **Current Drifted (`age +5` + class shift)** | **`0.5957`** | `0.8887` | `0.7450` | `0.4375` | `0.9333` | **`20.13%`** |

![Сравнение распределений при дрифте](reports/drift_comparison.png)

### Evidently Drift Detection
- **Dataset Drift**: `True` (**9 признаков**, доля `69.23%`).
- **`age` drift**: `detected = True` (`K-S p_value = 0.0178`).
- **`target` drift**: `detected = True` (`Z-test p_value = 0.0`).

### Fairness по признаку `sex`

| Группа | Count | Accuracy | F1-score | Precision | Recall | Selection Rate | FPR | FNR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **female** | 49 | `0.8980` | **`0.7059`** | `0.6667` | `0.7500` | `0.1837` | `0.0732` | **`0.2500`** |
| **male** | 249 | `0.8916` | **`0.9137`** | `0.8720` | `0.9597` | `0.6586` | `0.2100` | **`0.0403`** |

- **Demographic Parity Difference**: `0.4750` (`ratio = 0.2789`)
- **Equalized Odds Difference**: `0.2097`
- **F1 Gap (`female - male`)**: `-0.2079`

![Fairness по признаку sex](reports/fairness_by_sex.png)

---

## Структура проекта

```text
heart-disease-monitoring/
├── src/
│   ├── data.py                 # Загрузка Heart Disease (OpenML) и имитация дрифта
│   ├── train.py                # Обучение CatBoost и сохранение выборок/модели
│   ├── evaluate.py             # Отчёт Evidently, Fairness (Fairlearn) и графики
│   └── exporter.py             # Prometheus HTTP-экспортер метрик модели
├── notebooks/
│   └── heart_monitoring_demo.ipynb  # Выполненный Jupyter Notebook со всеми шагами
├── monitoring/
│   ├── prometheus.yml          # Scrape-конфиг Prometheus
│   ├── alert_rules.yml         # Алерты: ModelF1ScoreDropped, ModelDataDriftDetected, ModelFairnessGapHigh
│   └── alertmanager.yml        # Конфиг Alertmanager
├── reports/                    # Отчёт Evidently, графики, JSON/CSV-сводки
├── data/                       # Reference, clean и drifted выборки
├── models/                     # Сохранённая модель CatBoost
├── Dockerfile
├── docker-compose.yml
└── DEMO_GUIDE.md               # Сценарий для видео / презентации
```

---

## Запуск

### 1. Обучение модели, генерация отчёта Evidently и Fairness (Шаги 01–05)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.train
python -m src.evaluate
```

### 2. Запуск стека Prometheus + Alertmanager (Шаг 06)
```bash
docker compose up --build
```
- Метрики экспортера: http://localhost:8000/metrics
- Prometheus Graph (`heart_model_f1_score`): http://localhost:9090/graph
- Prometheus Alerts (`ModelF1ScoreDropped`): http://localhost:9090/alerts
- Alertmanager UI: http://localhost:9093

Через 35 секунд после старта экспортер автоматически переключается с референсного потока (`F1 ≈ 0.90`) на поток с дрифтом (`F1 < 0.78`), после чего в Prometheus загорается алерт **`ModelF1ScoreDropped`**. Подробный сценарий демонстрации — в [`DEMO_GUIDE.md`](DEMO_GUIDE.md).
