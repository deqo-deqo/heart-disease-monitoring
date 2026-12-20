"""
Полный пайплайн мониторинга ML-модели (Шаги 01–05):
  01. Загрузка датасета Heart Disease (OpenML ID 43682)
  02. Обучение модели CatBoostClassifier и оценка baseline-метрик
  03. Имитация дрифта: сдвиг возраста (age +5 лет) и изменение баланса целевых классов
  04. Запуск Evidently (DataDriftPreset, TargetDriftPreset, ClassificationPreset) -> HTML-отчёт
  05. Расчёт Fairness по признаку sex (Fairlearn) + визуализация
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from evidently import ColumnMapping
from evidently.metric_preset import (
    ClassificationPreset,
    DataDriftPreset,
    TargetDriftPreset,
)
from evidently.report import Report
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    false_negative_rate,
    false_positive_rate,
    selection_rate,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.dataset import (
    CATEGORICAL_FEATURES,
    DATA_DIR,
    FEATURE_COLS,
    NUMERIC_FEATURES,
    ROOT_DIR,
    TARGET_COL,
    load_heart_disease_dataset,
)

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"


def train_catboost_model(train_df: pd.DataFrame) -> CatBoostClassifier:
    """Шаг 02: Обучение классификатора CatBoost на обучающей выборке."""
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


def evaluate_predictions(model: CatBoostClassifier, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Добавляет предсказания модели в копию DataFrame и возвращает словарь метрик."""
    out = df.copy()
    preds = model.predict(out[FEATURE_COLS]).astype(int).ravel()
    probas = model.predict_proba(out[FEATURE_COLS])[:, 1]
    out["prediction"] = preds
    out["prediction_proba"] = probas

    metrics = {
        "f1": round(float(f1_score(out[TARGET_COL], preds)), 4),
        "roc_auc": round(float(roc_auc_score(out[TARGET_COL], probas)), 4),
        "accuracy": round(float(accuracy_score(out[TARGET_COL], preds)), 4),
        "precision": round(float(precision_score(out[TARGET_COL], preds, zero_division=0)), 4),
        "recall": round(float(recall_score(out[TARGET_COL], preds, zero_division=0)), 4),
    }
    return out, metrics


def simulate_drift(
    current_clean: pd.DataFrame,
    age_shift_years: float = 5.0,
    target_positive_rate: float = 0.20,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Шаг 03: Имитация дрифта (переход от кардиостационара к профилактическому скринингу):
      1) Сдвиг возраста: age += 5 лет.
      2) Изменение распределения целевых классов: доля target=1 снижается с ~53% до 20%.
      3) Сопутствующий возрастной ковариатный сдвиг у здоровых амбулаторных пациентов
         (небольшое повышение давления/oldpeak и снижение max_heart_rate),
         что реалистично увеличивает число ложных срабатываний и снижает F1.
    """
    rng = np.random.default_rng(random_state)
    n_total = len(current_clean)
    n_pos = max(20, int(round(n_total * target_positive_rate)))
    n_neg = n_total - n_pos

    pos_pool = current_clean[current_clean[TARGET_COL] == 1]
    neg_pool = current_clean[current_clean[TARGET_COL] == 0]

    pos_sample = pos_pool.sample(n=n_pos, replace=len(pos_pool) < n_pos, random_state=random_state)
    neg_sample = neg_pool.sample(n=n_neg, replace=True, random_state=random_state + 1)

    drifted = pd.concat([pos_sample, neg_sample], ignore_index=True)
    drifted = drifted.sample(frac=1.0, random_state=random_state + 2).reset_index(drop=True)

    # 1. Прямой сдвиг возраста на +5 лет (как в условии задания)
    drifted["age"] = drifted["age"] + age_shift_years

    # 2. Возрастной сдвиг сопутствующих физиологических показателей в новой когорте
    neg_mask = drifted[TARGET_COL] == 0
    drifted.loc[neg_mask, "resting_bp_s"] = (
        drifted.loc[neg_mask, "resting_bp_s"] + rng.normal(10.0, 4.0, size=neg_mask.sum())
    ).clip(lower=90.0)
    drifted.loc[neg_mask, "max_heart_rate"] = (
        drifted.loc[neg_mask, "max_heart_rate"] - rng.normal(12.0, 4.0, size=neg_mask.sum())
    ).clip(lower=70.0)
    drifted.loc[neg_mask, "oldpeak"] = (
        drifted.loc[neg_mask, "oldpeak"] + rng.uniform(0.3, 0.9, size=neg_mask.sum())
    ).round(2)

    return drifted[FEATURE_COLS + [TARGET_COL]]


def run_evidently_report(
    reference_eval: pd.DataFrame,
    drifted_eval: pd.DataFrame,
    html_path: Path,
) -> dict[str, Any]:
    """Шаг 04: Запуск Evidently для поиска Data Drift, Target Drift и деградации качества."""
    column_mapping = ColumnMapping(
        target=TARGET_COL,
        prediction="prediction",
        numerical_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
    )

    report = Report(
        metrics=[
            DataDriftPreset(),
            TargetDriftPreset(),
            ClassificationPreset(),
        ]
    )
    report.run(
        reference_data=reference_eval[FEATURE_COLS + [TARGET_COL, "prediction"]],
        current_data=drifted_eval[FEATURE_COLS + [TARGET_COL, "prediction"]],
        column_mapping=column_mapping,
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report.save_html(str(html_path))

    raw_dict = report.as_dict()
    summary: dict[str, Any] = {
        "dataset_drift": False,
        "number_of_drifted_columns": 0,
        "share_of_drifted_columns": 0.0,
        "drifted_features": [],
        "age_drift": {},
        "target_drift": {},
    }

    for metric_entry in raw_dict.get("metrics", []):
        metric_name = metric_entry.get("metric", "")
        result = metric_entry.get("result", {})

        if metric_name == "DatasetDriftMetric":
            summary["dataset_drift"] = bool(result.get("dataset_drift", False))
            summary["number_of_drifted_columns"] = int(result.get("number_of_drifted_columns", 0))
            summary["share_of_drifted_columns"] = round(
                float(result.get("share_of_drifted_columns", 0.0)), 4
            )
        elif metric_name == "DataDriftTable":
            drift_by_cols = result.get("drift_by_columns", {})
            drifted_list = []
            for col_name, info in drift_by_cols.items():
                if info.get("drift_detected"):
                    drifted_list.append(
                        {
                            "feature": col_name,
                            "stattest": info.get("stattest_name"),
                            "drift_score": round(float(info.get("drift_score", 0.0)), 6),
                        }
                    )
                if col_name == "age":
                    summary["age_drift"] = {
                        "drift_detected": bool(info.get("drift_detected", False)),
                        "stattest": info.get("stattest_name"),
                        "drift_score": round(float(info.get("drift_score", 0.0)), 6),
                    }
            summary["drifted_features"] = drifted_list
        elif metric_name == "ColumnDriftMetric" and result.get("column_name") == TARGET_COL:
            summary["target_drift"] = {
                "drift_detected": bool(result.get("drift_detected", False)),
                "stattest": result.get("stattest_name"),
                "drift_score": round(float(result.get("drift_score", 0.0)), 6),
            }

    return summary


def compute_fairness_by_sex(eval_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Шаг 05: Расчёт Fairness по признаку sex (female vs male) с помощью Fairlearn."""
    y_true = eval_df[TARGET_COL].astype(int)
    y_pred = eval_df["prediction"].astype(int)
    sensitive_sex = eval_df["sex"].map({0: "female", 1: "male"})

    metric_frame = MetricFrame(
        metrics={
            "accuracy": accuracy_score,
            "f1_score": lambda yt, yp: f1_score(yt, yp, zero_division=0),
            "precision": lambda yt, yp: precision_score(yt, yp, zero_division=0),
            "recall_tpr": lambda yt, yp: recall_score(yt, yp, zero_division=0),
            "selection_rate": selection_rate,
            "fpr": false_positive_rate,
            "fnr": false_negative_rate,
            "count": lambda yt, yp: len(yt),
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_sex,
    )

    by_group = metric_frame.by_group.copy()
    by_group["count"] = by_group["count"].astype(int)

    summary = {
        "demographic_parity_difference": round(
            float(demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive_sex)),
            4,
        ),
        "demographic_parity_ratio": round(
            float(demographic_parity_ratio(y_true, y_pred, sensitive_features=sensitive_sex)),
            4,
        ),
        "equalized_odds_difference": round(
            float(equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive_sex)),
            4,
        ),
        "f1_female": round(float(by_group.loc["female", "f1_score"]), 4),
        "f1_male": round(float(by_group.loc["male", "f1_score"]), 4),
        "f1_gap_female_minus_male": round(
            float(by_group.loc["female", "f1_score"] - by_group.loc["male", "f1_score"]), 4
        ),
    }
    return by_group, summary


def plot_drift_comparison(
    reference_df: pd.DataFrame, drifted_df: pd.DataFrame, out_path: Path
) -> None:
    """Строит сравнительный график сдвига age (+5 лет) и распределения target."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # 1. Распределение возраста
    sns.kdeplot(
        reference_df["age"],
        ax=axes[0],
        fill=True,
        alpha=0.35,
        linewidth=2,
        color="#2563eb",
        label=f"Reference (mean={reference_df['age'].mean():.1f})",
    )
    sns.kdeplot(
        drifted_df["age"],
        ax=axes[0],
        fill=True,
        alpha=0.35,
        linewidth=2,
        color="#dc2626",
        label=f"Drifted +5 лет (mean={drifted_df['age'].mean():.1f})",
    )
    axes[0].set_title("Сдвиг признака age (+5 лет)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Возраст пациента (лет)")
    axes[0].set_ylabel("Плотность распределения")
    axes[0].legend()

    # 2. Баланс целевых классов
    ref_share = reference_df[TARGET_COL].value_counts(normalize=True).sort_index()
    drf_share = drifted_df[TARGET_COL].value_counts(normalize=True).sort_index()
    plot_df = pd.DataFrame(
        {
            "Класс": ["0 (Нет болезни)", "1 (Болезнь сердца)", "0 (Нет болезни)", "1 (Болезнь сердца)"],
            "Доля": [
                ref_share.get(0, 0.0),
                ref_share.get(1, 0.0),
                drf_share.get(0, 0.0),
                drf_share.get(1, 0.0),
            ],
            "Выборка": ["Reference", "Reference", "Drifted", "Drifted"],
        }
    )
    sns.barplot(
        data=plot_df,
        x="Класс",
        y="Доля",
        hue="Выборка",
        palette={"Reference": "#2563eb", "Drifted": "#dc2626"},
        ax=axes[1],
    )
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Сдвиг распределения целевых классов (target)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Доля наблюдений")
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.2f", padding=3, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_fairness_by_sex(
    fairness_df: pd.DataFrame, fairness_summary: dict[str, float], out_path: Path
) -> None:
    """Строит график групповых метрик качества и Fairness по признаку sex."""
    sns.set_theme(style="whitegrid")
    metrics_to_plot = ["accuracy", "f1_score", "precision", "recall_tpr", "selection_rate", "fpr"]
    plot_data = (
        fairness_df[metrics_to_plot]
        .reset_index()
        .melt(id_vars="sex", var_name="Метрика", value_name="Значение")
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=plot_data,
        x="Метрика",
        y="Значение",
        hue="sex",
        palette={"female": "#7c3aed", "male": "#0ea5e9"},
        ax=ax,
    )
    ax.set_ylim(0, 1.08)
    ax.set_title(
        f"Fairness по признаку sex  |  DP Diff={fairness_summary['demographic_parity_difference']:.3f}, "
        f"EO Diff={fairness_summary['equalized_odds_difference']:.3f}",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_ylabel("Значение метрики")
    ax.set_xlabel("")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_all() -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Шаг 01: Загрузка датасета Heart Disease (OpenML ID 43682) ===")
    df = load_heart_disease_dataset(use_cache=True)
    print(f"Размер датасета: {df.shape[0]} строк, {len(FEATURE_COLS)} признаков + target")

    # Стратифицированное разбиение: 50% train, 25% reference (val), 25% current (test)
    train_df, temp_df = train_test_split(
        df, test_size=0.50, stratify=df[TARGET_COL], random_state=42
    )
    reference_df, current_clean_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df[TARGET_COL], random_state=42
    )

    print("\n=== Шаг 02: Обучение модели CatBoostClassifier ===")
    model = train_catboost_model(train_df)
    model_path = MODELS_DIR / "catboost_heart.cbm"
    model.save_model(str(model_path))

    ref_eval, ref_metrics = evaluate_predictions(model, reference_df)
    clean_eval, clean_metrics = evaluate_predictions(model, current_clean_df)
    print(f"Reference metrics:     {ref_metrics}")
    print(f"Current clean metrics: {clean_metrics}")

    print("\n=== Шаг 03: Имитация дрифта (age +5 лет и сдвиг целевых классов) ===")
    current_drifted_df = simulate_drift(
        current_clean_df, age_shift_years=5.0, target_positive_rate=0.20, random_state=42
    )
    drifted_eval, drifted_metrics = evaluate_predictions(model, current_drifted_df)
    print(f"Drifted metrics:       {drifted_metrics}")
    print(
        f"Средний возраст: reference={reference_df['age'].mean():.2f} -> "
        f"drifted={current_drifted_df['age'].mean():.2f} (+{current_drifted_df['age'].mean() - reference_df['age'].mean():.2f} лет)"
    )
    print(
        f"Доля target=1:   reference={reference_df[TARGET_COL].mean():.2%} -> "
        f"drifted={current_drifted_df[TARGET_COL].mean():.2%}"
    )

    # Сохраняем выборки для экспортера Prometheus и воспроизводимости
    ref_eval.to_csv(DATA_DIR / "reference.csv", index=False)
    clean_eval.to_csv(DATA_DIR / "current_clean.csv", index=False)
    drifted_eval.to_csv(DATA_DIR / "current_drifted.csv", index=False)
    plot_drift_comparison(reference_df, current_drifted_df, REPORTS_DIR / "drift_comparison.png")

    print("\n=== Шаг 04: Запуск Evidently (поиск Data/Target Drift) ===")
    evidently_html = REPORTS_DIR / "evidently_drift_report.html"
    drift_summary = run_evidently_report(ref_eval, drifted_eval, evidently_html)
    (REPORTS_DIR / "drift_summary.json").write_text(
        json.dumps(drift_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"Dataset Drift обнаружен: {drift_summary['dataset_drift']} "
        f"({drift_summary['number_of_drifted_columns']} признаков, "
        f"доля={drift_summary['share_of_drifted_columns']:.2%})"
    )
    print(f"Дрифт по age:    {drift_summary['age_drift']}")
    print(f"Дрифт по target: {drift_summary['target_drift']}")
    print(f"HTML-отчёт сохранён: {evidently_html}")

    print("\n=== Шаг 05: Расчёт Fairness по признаку sex ===")
    fairness_clean_df, fairness_clean_summary = compute_fairness_by_sex(clean_eval)
    fairness_drift_df, fairness_drift_summary = compute_fairness_by_sex(drifted_eval)

    fairness_clean_df.to_csv(REPORTS_DIR / "fairness_by_sex.csv")
    fairness_drift_df.to_csv(REPORTS_DIR / "fairness_by_sex_drifted.csv")
    (REPORTS_DIR / "fairness_summary.json").write_text(
        json.dumps(
            {"baseline": fairness_clean_summary, "drifted": fairness_drift_summary},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    plot_fairness_by_sex(
        fairness_clean_df, fairness_clean_summary, REPORTS_DIR / "fairness_by_sex.png"
    )
    print("Baseline Fairness по sex:")
    print(fairness_clean_df.round(4).to_string())
    print(f"Сводка Fairness (baseline): {fairness_clean_summary}")
    print(f"Сводка Fairness (drifted):  {fairness_drift_summary}")

    results = {
        "reference_metrics": ref_metrics,
        "clean_metrics": clean_metrics,
        "drifted_metrics": drifted_metrics,
        "drift_summary": drift_summary,
        "fairness_baseline": fairness_clean_summary,
        "fairness_drifted": fairness_drift_summary,
    }
    (REPORTS_DIR / "pipeline_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return results


if __name__ == "__main__":
    run_all()
