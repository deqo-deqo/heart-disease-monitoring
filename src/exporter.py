"""Prometheus-экспортер метрик качества (F1), дрифта и Fairness модели CatBoost."""

import csv
import math
import os
import random
import time
from pathlib import Path

from prometheus_client import Gauge, start_http_server

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
NUMERIC_COLS = ("age", "resting_bp_s", "cholesterol", "max_heart_rate", "oldpeak")

MODEL_F1 = Gauge("heart_model_f1_score", "Current F1-score of Heart Disease CatBoost model")
MODEL_ACCURACY = Gauge("heart_model_accuracy", "Current Accuracy of Heart Disease CatBoost model")
MODEL_F1_BY_SEX = Gauge("heart_model_f1_by_sex", "F1-score grouped by sex", ["sex"])
FAIRNESS_F1_GAP = Gauge("heart_fairness_f1_gap_by_sex", "F1 difference (female - male)")
FEATURE_AGE_MEAN = Gauge("heart_feature_age_mean", "Mean patient age in current batch")
DATA_DRIFT_DETECTED = Gauge("heart_data_drift_detected", "1 if data drift detected, else 0")
DATA_DRIFT_SHARE = Gauge("heart_data_drift_share", "Share of numeric features with KS drift (p < 0.05)")


def load_rows(path: Path) -> list[dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def f1_score_binary(y_true: list[int], y_pred: list[int]) -> float:
    tp = sum(t == 1 and p == 1 for t, p in zip(y_true, y_pred))
    fp = sum(t == 0 and p == 1 for t, p in zip(y_true, y_pred))
    fn = sum(t == 1 and p == 0 for t, p in zip(y_true, y_pred))
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else 0.0


def ks_drifted(ref_vals: list[float], cur_vals: list[float]) -> bool:
    """Двухвыборочный критерий Колмогорова-Смирнова (уровень значимости alpha = 0.05)."""
    a, b = sorted(ref_vals), sorted(cur_vals)
    na, nb = len(a), len(b)
    i = j = 0
    max_d = 0.0
    while i < na and j < nb:
        if a[i] <= b[j]:
            i += 1
        else:
            j += 1
        max_d = max(max_d, abs(i / na - j / nb))
    critical = 1.36 * math.sqrt((na + nb) / (na * nb))
    return max_d > critical


def evaluate_batch(ref_rows: list[dict[str, float]], batch: list[dict[str, float]]) -> dict[str, float]:
    """Считает F1, Accuracy, Fairness по sex и KS-дрифт на одном батче предсказаний CatBoost."""
    y_true = [int(r["target"]) for r in batch]
    y_pred = [int(r["prediction"]) for r in batch]

    fem_t = [int(r["target"]) for r in batch if int(r["sex"]) == 0]
    fem_p = [int(r["prediction"]) for r in batch if int(r["sex"]) == 0]
    male_t = [int(r["target"]) for r in batch if int(r["sex"]) == 1]
    male_p = [int(r["prediction"]) for r in batch if int(r["sex"]) == 1]

    f1_female = f1_score_binary(fem_t, fem_p)
    f1_male = f1_score_binary(male_t, male_p)

    drifted = sum(
        ks_drifted([r[col] for r in ref_rows], [r[col] for r in batch]) for col in NUMERIC_COLS
    )
    drift_share = drifted / len(NUMERIC_COLS)

    return {
        "f1": f1_score_binary(y_true, y_pred),
        "accuracy": sum(t == p for t, p in zip(y_true, y_pred)) / len(batch),
        "f1_female": f1_female,
        "f1_male": f1_male,
        "f1_gap": f1_female - f1_male,
        "age_mean": sum(r["age"] for r in batch) / len(batch),
        "drift_share": drift_share,
        "drift_detected": float(drift_share >= 0.4),
    }


def update_metrics(metrics: dict[str, float]) -> None:
    MODEL_F1.set(metrics["f1"])
    MODEL_ACCURACY.set(metrics["accuracy"])
    MODEL_F1_BY_SEX.labels(sex="female").set(metrics["f1_female"])
    MODEL_F1_BY_SEX.labels(sex="male").set(metrics["f1_male"])
    FAIRNESS_F1_GAP.set(metrics["f1_gap"])
    FEATURE_AGE_MEAN.set(metrics["age_mean"])
    DATA_DRIFT_SHARE.set(metrics["drift_share"])
    DATA_DRIFT_DETECTED.set(metrics["drift_detected"])


def main() -> None:
    port = int(os.getenv("EXPORTER_PORT", "8000"))
    interval = int(os.getenv("UPDATE_INTERVAL_SEC", "5"))
    auto_drift_after = int(os.getenv("AUTO_DRIFT_AFTER_SEC", "35"))
    force_mode = os.getenv("STREAM_MODE", "").lower()

    ref_rows = load_rows(DATA_DIR / "reference.csv")
    clean_rows = load_rows(DATA_DIR / "current_clean.csv")
    drifted_rows = load_rows(DATA_DIR / "current_drifted.csv")

    start_http_server(port)
    print(f"Prometheus exporter запущен на http://localhost:{port}/metrics", flush=True)

    started_at = time.time()
    rng = random.Random(42)

    while True:
        if force_mode in ("healthy", "drifted"):
            mode = force_mode
        else:
            mode = "drifted" if (auto_drift_after > 0 and time.time() - started_at >= auto_drift_after) else "healthy"

        source = clean_rows if mode == "healthy" else drifted_rows
        batch = rng.choices(source, k=200)
        metrics = evaluate_batch(ref_rows, batch)
        update_metrics(metrics)

        print(f"[{mode:<7}] F1={metrics['f1']:.3f} | acc={metrics['accuracy']:.3f} | age={metrics['age_mean']:.1f} | drift={metrics['drift_share']:.2f}", flush=True)
        time.sleep(interval)


if __name__ == "__main__":
    main()
