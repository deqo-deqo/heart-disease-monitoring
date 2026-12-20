"""Загрузка датасета Heart Disease (OpenML ID 43682), разбиение и имитация дрифта."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_CACHE_PATH = DATA_DIR / "heart_disease_raw.csv"

OPENML_DATA_ID = 43682
TARGET_COL = "target"

NUMERIC_COLS = ["age", "resting_bp_s", "cholesterol", "max_heart_rate", "oldpeak"]
CATEGORICAL_COLS = [
    "sex",
    "chest_pain_type",
    "fasting_blood_sugar",
    "resting_ecg",
    "exercise_angina",
    "ST_slope",
]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS


def load_dataset(use_cache: bool = True) -> pd.DataFrame:
    """Загружает датасет Heart Disease из OpenML с локальным CSV-кэшем."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if use_cache and RAW_CACHE_PATH.exists():
        df = pd.read_csv(RAW_CACHE_PATH)
    else:
        df = fetch_openml(data_id=OPENML_DATA_ID, as_frame=True).frame.copy()
        df.to_csv(RAW_CACHE_PATH, index=False)

    for col in CATEGORICAL_COLS + [TARGET_COL]:
        df[col] = df[col].astype(int)
    for col in NUMERIC_COLS:
        df[col] = df[col].astype(float)
    return df[FEATURE_COLS + [TARGET_COL]].reset_index(drop=True)


def split_dataset(
    df: pd.DataFrame, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Стратифицированное разбиение: 50% train, 25% reference, 25% current_clean."""
    train_df, temp_df = train_test_split(
        df, test_size=0.50, stratify=df[TARGET_COL], random_state=random_state
    )
    ref_df, clean_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df[TARGET_COL], random_state=random_state
    )
    return train_df.reset_index(drop=True), ref_df.reset_index(drop=True), clean_df.reset_index(drop=True)


def simulate_drift(
    df: pd.DataFrame,
    age_shift: float = 5.0,
    positive_rate: float = 0.20,
    random_state: int = 42,
) -> pd.DataFrame:
    """Имитирует дрифт: сдвиг возраста +5 лет, сдвиг баланса классов и возрастной сдвиг признаков."""
    rng = np.random.default_rng(random_state)
    n_pos = max(20, int(round(len(df) * positive_rate)))
    n_neg = len(df) - n_pos

    pos_pool = df[df[TARGET_COL] == 1]
    pos = pos_pool.sample(n=n_pos, replace=len(pos_pool) < n_pos, random_state=random_state)
    neg = df[df[TARGET_COL] == 0].sample(n=n_neg, replace=True, random_state=random_state + 1)
    drifted = pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=random_state + 2).reset_index(drop=True)

    drifted["age"] += age_shift
    neg_mask = drifted[TARGET_COL] == 0
    drifted.loc[neg_mask, "resting_bp_s"] = (drifted.loc[neg_mask, "resting_bp_s"] + rng.normal(10.0, 4.0, neg_mask.sum())).clip(lower=90.0)
    drifted.loc[neg_mask, "max_heart_rate"] = (drifted.loc[neg_mask, "max_heart_rate"] - rng.normal(12.0, 4.0, neg_mask.sum())).clip(lower=70.0)
    drifted.loc[neg_mask, "oldpeak"] = (drifted.loc[neg_mask, "oldpeak"] + rng.uniform(0.3, 0.9, neg_mask.sum())).round(2)
    return drifted[FEATURE_COLS + [TARGET_COL]]
