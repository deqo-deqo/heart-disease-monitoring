"""
Шаг 01: Загрузка и подготовка медицинского датасета Heart Disease (OpenML ID 43682).
Содержит 1190 клинических наблюдений (объединённый UCI Heart Disease:
Cleveland, Hungarian, Switzerland, Long Beach VA / Statlog) с признаками age и sex.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_CACHE_PATH = DATA_DIR / "heart_disease_raw.csv"

OPENML_DATA_ID = 43682
TARGET_COL = "target"

FEATURE_COLS = [
    "age",
    "sex",
    "chest_pain_type",
    "resting_bp_s",
    "cholesterol",
    "fasting_blood_sugar",
    "resting_ecg",
    "max_heart_rate",
    "exercise_angina",
    "oldpeak",
    "ST_slope",
]

NUMERIC_FEATURES = [
    "age",
    "resting_bp_s",
    "cholesterol",
    "max_heart_rate",
    "oldpeak",
]

CATEGORICAL_FEATURES = [
    "sex",
    "chest_pain_type",
    "fasting_blood_sugar",
    "resting_ecg",
    "exercise_angina",
    "ST_slope",
]


def load_heart_disease_dataset(use_cache: bool = True) -> pd.DataFrame:
    """Загружает датасет Heart Disease через sklearn.datasets.fetch_openml с локальным кэшем."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if use_cache and RAW_CACHE_PATH.exists():
        df = pd.read_csv(RAW_CACHE_PATH)
    else:
        dataset = fetch_openml(data_id=OPENML_DATA_ID, as_frame=True)
        df = dataset.frame.copy()
        df.to_csv(RAW_CACHE_PATH, index=False)

    # Приводим целочисленные категориальные признаки и целевую переменную к int
    int_cols = [
        "sex",
        "chest_pain_type",
        "fasting_blood_sugar",
        "resting_ecg",
        "exercise_angina",
        "ST_slope",
        TARGET_COL,
    ]
    for col in int_cols:
        df[col] = df[col].astype(int)

    for col in NUMERIC_FEATURES:
        df[col] = df[col].astype(float)

    return df[FEATURE_COLS + [TARGET_COL]].reset_index(drop=True)
