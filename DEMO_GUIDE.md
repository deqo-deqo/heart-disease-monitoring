# Шпаргалка для записи видео / презентации со скриншотами

## Подготовка
1. Запустите Docker Desktop и поднимите стек:
   ```bash
   cd ~/Desktop/heart-disease-monitoring
   docker compose up --build -d
   ```
2. Откройте в браузере:
   - `reports/evidently_drift_report.html` (`open reports/evidently_drift_report.html`)
   - `http://localhost:8000/metrics`
   - `http://localhost:9090/alerts`
   - `http://localhost:9090/graph?g0.expr=heart_model_f1_score&g0.tab=0`
   - `http://localhost:9093` (Alertmanager)

## 6 кадров / слайдов по пунктам задания

1. **Датасет и CatBoost (Шаги 01–02)** — ноутбук `notebooks/heart_monitoring_demo.ipynb` (Heart Disease, 1190 строк, `age` и `sex`, baseline `F1 = 0.903`, `ROC-AUC = 0.943`).
2. **Имитация дрифта (Шаг 03)** — график `reports/drift_comparison.png` (`age +5 лет`, доля `target=1` падает с `52.9%` до `20.1%`, `F1` падает до `0.596`).
3. **Отчёт Evidently (Шаг 04)** — `reports/evidently_drift_report.html`: `Dataset Drift is detected` (9 признаков), дрифт по `age` (`p = 0.018`), дрифт по `target` (`p = 0.0`), падение `F1` и `Precision`.
4. **Fairness по `sex` (Шаг 05)** — `reports/fairness_by_sex.png`: при равной `Accuracy` (`~0.89`), `F1` у женщин `0.706` против `0.914` у мужчин, а `FNR` в 6 раз выше (`0.250` против `0.040`).
5. **Экспорт метрик в Prometheus (Шаг 06, часть 1)** — `http://localhost:8000/metrics` (`heart_model_f1_score`, `heart_model_f1_by_sex`, `heart_data_drift_detected`) и график `heart_model_f1_score` в Prometheus (`:9090/graph`), где через 35 секунд видна ступенька падения `F1` ниже `0.78`.
6. **Срабатывание алерта (Шаг 06, часть 2)** — `http://localhost:9090/alerts` (`ModelF1ScoreDropped` в статусе **FIRING**) и уведомление в Alertmanager (`http://localhost:9093`).

## Остановка
```bash
docker compose down
```
