"""Детекция дрифта (Evidently), расчёт Fairness по sex (Fairlearn) и сохранение графиков."""

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from evidently import ColumnMapping
from evidently.metric_preset import ClassificationPreset, DataDriftPreset, TargetDriftPreset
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
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.data import CATEGORICAL_COLS, DATA_DIR, FEATURE_COLS, NUMERIC_COLS, ROOT_DIR, TARGET_COL

REPORTS_DIR = ROOT_DIR / "reports"


def run_evidently(reference_df: pd.DataFrame, drifted_df: pd.DataFrame, html_path: Path) -> dict[str, Any]:
    """Строит HTML-отчёт Evidently и извлекает ключевую сводку по дрифту."""
    cols = FEATURE_COLS + [TARGET_COL, "prediction"]
    mapping = ColumnMapping(
        target=TARGET_COL,
        prediction="prediction",
        numerical_features=NUMERIC_COLS,
        categorical_features=CATEGORICAL_COLS,
    )
    report = Report(metrics=[DataDriftPreset(), TargetDriftPreset(), ClassificationPreset()])
    report.run(reference_data=reference_df[cols], current_data=drifted_df[cols], column_mapping=mapping)
    report.save_html(str(html_path))

    summary: dict[str, Any] = {"dataset_drift": False, "drifted_columns": 0, "drift_share": 0.0}
    for entry in report.as_dict().get("metrics", []):
        name, res = entry.get("metric"), entry.get("result", {})
        if name == "DatasetDriftMetric":
            summary["dataset_drift"] = bool(res.get("dataset_drift"))
            summary["drifted_columns"] = int(res.get("number_of_drifted_columns", 0))
            summary["drift_share"] = round(float(res.get("share_of_drifted_columns", 0.0)), 4)
        elif name == "DataDriftTable":
            cols_info = res.get("drift_by_columns", {})
            summary["drifted_features"] = [
                {"feature": col, "stattest": info.get("stattest_name"), "p_value": round(float(info.get("drift_score", 0.0)), 6)}
                for col, info in cols_info.items() if info.get("drift_detected")
            ]
            if "age" in cols_info:
                summary["age_drift"] = {
                    "detected": bool(cols_info["age"].get("drift_detected")),
                    "p_value": round(float(cols_info["age"].get("drift_score", 0.0)), 6),
                }
        elif name == "ColumnDriftMetric" and res.get("column_name") == TARGET_COL:
            summary["target_drift"] = {
                "detected": bool(res.get("drift_detected")),
                "p_value": round(float(res.get("drift_score", 0.0)), 6),
            }
    return summary


def compute_fairness(eval_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Считает групповые метрики и показатели Fairness по признаку sex (female / male)."""
    y_true = eval_df[TARGET_COL].astype(int)
    y_pred = eval_df["prediction"].astype(int)
    sex = eval_df["sex"].map({0: "female", 1: "male"})

    frame = MetricFrame(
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
        sensitive_features=sex,
    )
    by_group = frame.by_group.copy()
    by_group["count"] = by_group["count"].astype(int)

    summary = {
        "demographic_parity_difference": round(float(demographic_parity_difference(y_true, y_pred, sensitive_features=sex)), 4),
        "demographic_parity_ratio": round(float(demographic_parity_ratio(y_true, y_pred, sensitive_features=sex)), 4),
        "equalized_odds_difference": round(float(equalized_odds_difference(y_true, y_pred, sensitive_features=sex)), 4),
        "f1_female": round(float(by_group.loc["female", "f1_score"]), 4),
        "f1_male": round(float(by_group.loc["male", "f1_score"]), 4),
        "f1_gap": round(float(by_group.loc["female", "f1_score"] - by_group.loc["male", "f1_score"]), 4),
    }
    return by_group, summary


def plot_drift(reference_df: pd.DataFrame, drifted_df: pd.DataFrame, out_path: Path) -> None:
    """Сохраняет сравнение распределений age (+5 лет) и баланса классов target."""
    sns.set_theme(style="whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    sns.kdeplot(reference_df["age"], ax=ax1, fill=True, alpha=0.35, color="#2563eb", label=f"Reference (mean={reference_df['age'].mean():.1f})")
    sns.kdeplot(drifted_df["age"], ax=ax1, fill=True, alpha=0.35, color="#dc2626", label=f"Drifted +5 лет (mean={drifted_df['age'].mean():.1f})")
    ax1.set_title("Сдвиг признака age (+5 лет)", fontweight="bold")
    ax1.legend()

    shares = pd.DataFrame({
        "Reference": reference_df[TARGET_COL].value_counts(normalize=True),
        "Drifted": drifted_df[TARGET_COL].value_counts(normalize=True),
    }).rename(index={0: "0 (Нет болезни)", 1: "1 (Болезнь сердца)"})
    shares.plot(kind="bar", ax=ax2, color=["#2563eb", "#dc2626"], rot=0)
    ax2.set_ylim(0, 1.0)
    ax2.set_title("Сдвиг баланса классов (target)", fontweight="bold")
    for container in ax2.containers:
        ax2.bar_label(container, fmt="%.2f", padding=3, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_fairness(fairness_df: pd.DataFrame, summary: dict[str, float], out_path: Path) -> None:
    """Сохраняет график групповых метрик качества и Fairness по признаку sex."""
    sns.set_theme(style="whitegrid")
    cols = ["accuracy", "f1_score", "precision", "recall_tpr", "selection_rate", "fpr"]
    melted = fairness_df[cols].reset_index().melt(id_vars="sex", var_name="metric", value_name="value")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.barplot(data=melted, x="metric", y="value", hue="sex", palette={"female": "#7c3aed", "male": "#0ea5e9"}, ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_title(f"Fairness по sex | DP Diff={summary['demographic_parity_difference']:.3f}, EO Diff={summary['equalized_odds_difference']:.3f}", fontweight="bold")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ref_df = pd.read_csv(DATA_DIR / "reference.csv")
    clean_df = pd.read_csv(DATA_DIR / "current_clean.csv")
    drifted_df = pd.read_csv(DATA_DIR / "current_drifted.csv")

    drift_summary = run_evidently(ref_df, drifted_df, REPORTS_DIR / "evidently_drift_report.html")
    (REPORTS_DIR / "drift_summary.json").write_text(json.dumps(drift_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_drift(ref_df, drifted_df, REPORTS_DIR / "drift_comparison.png")

    fairness_df, fairness_summary = compute_fairness(clean_df)
    fairness_df.to_csv(REPORTS_DIR / "fairness_by_sex.csv")
    (REPORTS_DIR / "fairness_summary.json").write_text(json.dumps(fairness_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_fairness(fairness_df, fairness_summary, REPORTS_DIR / "fairness_by_sex.png")

    print("Evidently drift summary:", drift_summary["dataset_drift"], f"({drift_summary['drifted_columns']} cols, age={drift_summary.get('age_drift')}, target={drift_summary.get('target_drift')})")
    print("Fairness by sex:\n", fairness_df.round(4))
    print("Fairness summary:", fairness_summary)


if __name__ == "__main__":
    main()
