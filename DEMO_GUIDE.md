# Шпаргалка для записи видео / создания презентации со скриншотами

Ниже — готовый сценарий на 2–3 минуты, который закрывает все 6 пунктов задания.

---

## Подготовка перед записью

1. Откройте Docker Desktop и запустите стек мониторинга:
   ```bash
   cd ~/Desktop/heart-disease-monitoring
   docker compose up --build -d
   ```
2. Откройте 4 вкладки в браузере:
   - Вкладка 1: `reports/evidently_drift_report.html` (перетащите файл в браузер или откройте через `open reports/evidently_drift_report.html`)
   - Вкладка 2: `http://localhost:8000` (панель ML-экспортера)
   - Вкладка 3: `http://localhost:9090/alerts` (Prometheus Alerts)
   - Вкладка 4: `http://localhost:9090/graph?g0.expr=heart_model_f1_score&g0.tab=0` (график `F1` в Prometheus)

---

## Что показать по шагам (или какие 6 скриншотов сделать)

1. **Слайд / кадр 1 — Датасет и CatBoost (Шаги 01–02)**
   - Покажите `notebooks/heart_monitoring_demo.ipynb` (ячейки 1–2): датасет Heart Disease (`OpenML ID 43682`, 1190 строк, есть `age` и `sex`), обучение `CatBoostClassifier`, baseline `F1 = 0.903`, `ROC-AUC = 0.943`.

2. **Слайд / кадр 2 — Имитация дрифта (Шаг 03)**
   - Покажите график `reports/drift_comparison.png`: сдвиг возраста `age +5 лет` и падение доли положительного класса `target=1` с `52.9%` до `20.1%`, из-за чего `F1` падает с `0.903` до `0.616`.

3. **Слайд / кадр 3 — Отчёт Evidently (Шаг 04)**
   - Переключитесь на `reports/evidently_drift_report.html`:
     - Плашка **Dataset Drift is detected** (`9` признаков, `69.23%`).
     - Строка **`age`** — статус **Detected** (`K-S p_value = 0.018`).
     - Блок **Target Drift** — статус **Detected** (`p_value = 0.0`).
     - Блок **Classification Quality** — падение `F1` и `Precision`.

4. **Слайд / кадр 4 — Fairness по признаку `sex` (Шаг 05)**
   - Покажите `reports/fairness_by_sex.png` и таблицу из ноутбука:
     - Общая `Accuracy` почти одинаковая (`0.898` vs `0.892`), но `F1` у женщин `0.706` против `0.914` у мужчин, а `FNR` (доля пропущенных больных) у женщин `25%` против `4%` у мужчин.

5. **Слайд / кадр 5 — Экспорт `F1` в Prometheus (Шаг 06, часть 1)**
   - Откройте `http://localhost:8000` (нажмите «Подать чистый поток», покажите `F1 ≈ 0.89` и `/metrics`).
   - Затем нажмите красную кнопку **«Включить дрифт (Age +5 лет & сдвиг классов)»** — `F1` сразу падает ниже `0.78`.

6. **Слайд / кадр 6 — Срабатывание алерта в Prometheus (Шаг 06, часть 2)**
   - Через 15 секунд обновите `http://localhost:9090/alerts`: алерт **`ModelF1ScoreDropped`** перешёл в красный статус **FIRING** (плюс `ModelDataDriftDetected`).
   - Покажите график `heart_model_f1_score` в `http://localhost:9090/graph` (ступенька падения `F1` ниже порога) и таблицу пришедших вебхуков от Alertmanager внизу страницы `http://localhost:8000`.

## Остановка после записи
```bash
docker compose down
```
