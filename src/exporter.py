"""Prometheus-экспортер метрик качества (F1), дрифта и Fairness модели CatBoost."""

import os
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from prometheus_client import Gauge, start_http_server
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.data import DATA_DIR, FEATURE_COLS, NUMERIC_COLS, TARGET_COL
from src.train import MODEL_PATH

MODEL_F1 = Gauge("heart_model_f1_score", "Current F1-score of Heart Disease CatBoost model")
MODEL_ROC_AUC = Gauge("heart_model_roc_auc", "Current ROC-AUC of Heart Disease CatBoost model")
MODEL_ACCURACY = Gauge("heart_model_accuracy", "Current Accuracy of Heart Disease CatBoost model")
MODEL_F1_BY_SEX = Gauge("heart_model_f1_by_sex", "F1-score grouped by sex", ["sex"])
FAIRNESS_F1_GAP = Gauge("heart_fairness_f1_gap_by_sex", "F1 difference (female - male)")
FEATURE_AGE_MEAN = Gauge("heart_feature_age_mean", "Mean patient age in current batch")
DATA_DRIFT_DETECTED = Gauge("heart_data_drift_detected", "1 if data drift detected, else 0")
DATA_DRIFT_SHARE = Gauge("heart_data_drift_share", "Share of numeric features with KS p < 0.05")


def evaluate_batch(model: CatBoostClassifier, ref_df: pd.DataFrame, batch: pd.DataFrame) -> dict[str, float]:
    """Считает F1, ROC-AUC, Fairness по sex и KS-дрифт на одном батче."""
    y_true = batch[TARGET_COL].astype(int).to_numpy()
    y_pred = model.predict(batch[FEATURE_COLS]).astype(int).ravel()
    y_proba = model.predict_proba(batch[FEATURE_COLS])[:, 1]

    female = batch["sex"].to_numpy() == 0
    male = ~female
    f1_female = float(f1_score(y_true[female], y_pred[female], zero_division=0)) if female.sum() > 2 else 0.0
    f1_male = float(f1_score(y_true[male], y_pred[male], zero_division=0)) if male.sum() > 2 else 0.0

    drifted = sum(ks_2samp(ref_df[col], batch[col]).pvalue < 0.05 for col in NUMERIC_COLS)
    drift_share = drifted / len(NUMERIC_COLS)

    return {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)) if len(np.unique(y_true)) > 1 else 0.5,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_female": f1_female,
        "f1_male": f1_male,
        "f1_gap": f1_female - f1_male,
        "age_mean": float(batch["age"].mean()),
        "drift_share": drift_share,
        "drift_detected": float(drift_share >= 0.4),
    }


def update_metrics(metrics: dict[str, float]) -> None:
    """Публикует рассчитанные значения в Prometheus Gauges."""
    MODEL_F1.set(metrics["f1"])
    MODEL_ROC_AUC.set(metrics["roc_auc"])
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

    ref_df = pd.read_csv(DATA_DIR / "reference.csv")
    clean_df = pd.read_csv(DATA_DIR / "current_clean.csv")
    drifted_df = pd.read_csv(DATA_DIR / "current_drifted.csv")

    model = CatBoostClassifier()
    model.load_model(str(MODEL_PATH))

    start_http_server(port)
    print(f"Prometheus exporter запущен на http://localhost:{port}/metrics", flush=True)

    started_at = time.time()
    rng = np.random.default_rng(42)

    while True:
        if force_mode in ("healthy", "drifted"):
            mode = force_mode
        else:
            mode = "drifted" if (auto_drift_after > 0 and time.time() - started_at >= auto_drift_after) else "healthy"

        source = clean_df if mode == "healthy" else drifted_df
        batch = source.iloc[rng.choice(len(source), size=200, replace=True)]
        metrics = evaluate_batch(model, ref_df, batch)
        update_metrics(metrics)

        print(f"[{mode:<7}] F1={metrics['f1']:.3f} | AUC={metrics['roc_auc']:.3f} | age={metrics['age_mean']:.1f} | drift={metrics['drift_share']:.2f}", flush=True)
        time.sleep(interval)


if __name__ == "__main__":
    main()
