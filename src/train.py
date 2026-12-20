"""Обучение модели CatBoost, генерация предсказаний и подготовка выборок."""

from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from src.data import DATA_DIR, FEATURE_COLS, ROOT_DIR, TARGET_COL, load_dataset, simulate_drift, split_dataset

MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "catboost_heart.cbm"


def train_model(train_df: pd.DataFrame) -> CatBoostClassifier:
    """Обучает бинарный классификатор CatBoost."""
    model = CatBoostClassifier(
        iterations=400,
        depth=5,
        learning_rate=0.05,
        eval_metric="F1",
        random_seed=42,
        verbose=False,
    )
    model.fit(train_df[FEATURE_COLS], train_df[TARGET_COL])
    return model


def predict_and_score(model: CatBoostClassifier, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Добавляет предсказания модели в DataFrame и считает базовые метрики классификации."""
    scored = df.copy()
    preds = model.predict(scored[FEATURE_COLS]).astype(int).ravel()
    probas = model.predict_proba(scored[FEATURE_COLS])[:, 1]
    scored["prediction"] = preds
    scored["prediction_proba"] = probas

    metrics = {
        "f1": round(float(f1_score(scored[TARGET_COL], preds)), 4),
        "roc_auc": round(float(roc_auc_score(scored[TARGET_COL], probas)), 4),
        "accuracy": round(float(accuracy_score(scored[TARGET_COL], preds)), 4),
        "precision": round(float(precision_score(scored[TARGET_COL], preds, zero_division=0)), 4),
        "recall": round(float(recall_score(scored[TARGET_COL], preds, zero_division=0)), 4),
    }
    return scored, metrics


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    train_df, ref_df, clean_df = split_dataset(df)
    drifted_df = simulate_drift(clean_df)

    model = train_model(train_df)
    model.save_model(str(MODEL_PATH))

    for name, split in [("reference", ref_df), ("current_clean", clean_df), ("current_drifted", drifted_df)]:
        scored, metrics = predict_and_score(model, split)
        scored.to_csv(DATA_DIR / f"{name}.csv", index=False)
        print(f"{name:<16} -> {metrics}")


if __name__ == "__main__":
    main()
