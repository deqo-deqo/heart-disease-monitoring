"""Генерация Jupyter Notebook с демонстрацией всех 6 шагов задания."""

from pathlib import Path
import nbformat as nbf


def build_notebook() -> Path:
    root = Path(__file__).resolve().parent.parent
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    nb["cells"] = [
        nbf.v4.new_markdown_cell(
            "# Система мониторинга ML-модели (Heart Disease + CatBoost + Evidently + Fairlearn + Prometheus)\n\n"
            "В этом ноутбуке последовательно реализованы все 6 шагов практического задания:\n"
            "1. **Загрузка датасета**: медицинский датасет **Heart Disease** (`OpenML ID 43682`, 1190 клинических наблюдений, признаки `age`, `sex` и кардиологические показатели).\n"
            "2. **Обучение модели**: `CatBoostClassifier`, оценка baseline-метрик (`F1`, `ROC-AUC`, `Accuracy`).\n"
            "3. **Имитация дрифта**: сдвиг возраста `age +5 лет` + изменение распределения целевых классов (`target=1` с ~53% до ~20%) + возрастной ковариатный сдвиг.\n"
            "4. **Детекция дрифта через Evidently**: генерация интерактивного HTML-отчёта (`DataDriftPreset`, `TargetDriftPreset`, `ClassificationPreset`).\n"
            "5. **Оценка Fairness по признаку `sex`**: расчёт `Demographic Parity`, `Equalized Odds` и групповых метрик (`F1`, `Recall`, `FPR`, `FNR`) для `female` и `male`.\n"
            "6. **Экспорт `F1` в Prometheus и настройка алерта**: демонстрация метрик экспортера и правила алерта `ModelF1ScoreDropped (F1 < 0.78)`."
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "if str(ROOT) not in sys.path:\n"
            "    sys.path.insert(0, str(ROOT))\n\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n"
            "from sklearn.model_selection import train_test_split\n\n"
            "from src.dataset import FEATURE_COLS, TARGET_COL, load_heart_disease_dataset\n"
            "from src.pipeline import (\n"
            "    compute_fairness_by_sex,\n"
            "    evaluate_predictions,\n"
            "    plot_drift_comparison,\n"
            "    plot_fairness_by_sex,\n"
            "    run_evidently_report,\n"
            "    simulate_drift,\n"
            "    train_catboost_model,\n"
            ")"
        ),
        nbf.v4.new_markdown_cell("## Шаг 01. Загрузка датасета Heart Disease (OpenML ID 43682)"),
        nbf.v4.new_code_cell(
            "df = load_heart_disease_dataset(use_cache=True)\n"
            "print(f'Размер датасета: {df.shape}')\n"
            "print('Распределение по полу (0=female, 1=male):')\n"
            "print(df['sex'].value_counts().rename({0: 'female', 1: 'male'}))\n"
            "print('\\nБаланс классов (target):')\n"
            "print(df[TARGET_COL].value_counts(normalize=True).round(4))\n"
            "df.head()"
        ),
        nbf.v4.new_markdown_cell("## Шаг 02. Обучение модели CatBoostClassifier"),
        nbf.v4.new_code_cell(
            "train_df, temp_df = train_test_split(\n"
            "    df, test_size=0.50, stratify=df[TARGET_COL], random_state=42\n"
            ")\n"
            "reference_df, current_clean_df = train_test_split(\n"
            "    temp_df, test_size=0.50, stratify=temp_df[TARGET_COL], random_state=42\n"
            ")\n\n"
            "model = train_catboost_model(train_df)\n"
            "ref_eval, ref_metrics = evaluate_predictions(model, reference_df)\n"
            "clean_eval, clean_metrics = evaluate_predictions(model, current_clean_df)\n\n"
            "pd.DataFrame({'Reference (Val)': ref_metrics, 'Current Clean (Test)': clean_metrics})"
        ),
        nbf.v4.new_markdown_cell("## Шаг 03. Имитация дрифта (`age +5 лет` и сдвиг целевых классов)"),
        nbf.v4.new_code_cell(
            "current_drifted_df = simulate_drift(\n"
            "    current_clean_df,\n"
            "    age_shift_years=5.0,\n"
            "    target_positive_rate=0.20,\n"
            "    random_state=42,\n"
            ")\n"
            "drifted_eval, drifted_metrics = evaluate_predictions(model, current_drifted_df)\n\n"
            "comparison = pd.DataFrame({\n"
            "    'Reference': ref_metrics,\n"
            "    'Current Clean': clean_metrics,\n"
            "    'Current Drifted': drifted_metrics,\n"
            "})\n"
            "display(comparison)\n\n"
            "print(f\"Средний возраст: reference={reference_df['age'].mean():.2f} -> drifted={current_drifted_df['age'].mean():.2f}\")\n"
            "print(f\"Доля target=1:   reference={reference_df[TARGET_COL].mean():.2%} -> drifted={current_drifted_df[TARGET_COL].mean():.2%}\")\n\n"
            "plot_drift_comparison(reference_df, current_drifted_df, ROOT / 'reports' / 'drift_comparison.png')\n"
            "display(Image(filename=str(ROOT / 'reports' / 'drift_comparison.png')))"
        ),
        nbf.v4.new_markdown_cell("## Шаг 04. Поиск дрифта с помощью Evidently"),
        nbf.v4.new_code_cell(
            "html_report_path = ROOT / 'reports' / 'evidently_drift_report.html'\n"
            "drift_summary = run_evidently_report(ref_eval, drifted_eval, html_report_path)\n\n"
            "print(f\"Dataset Drift обнаружен: {drift_summary['dataset_drift']}\")\n"
            "print(f\"Количество признаков с дрифтом: {drift_summary['number_of_drifted_columns']} ({drift_summary['share_of_drifted_columns']:.1%})\")\n"
            "print(f\"Дрифт по age:    {drift_summary['age_drift']}\")\n"
            "print(f\"Дрифт по target: {drift_summary['target_drift']}\")\n"
            "print(f\"Интерактивный HTML-отчёт: {html_report_path}\")\n\n"
            "pd.DataFrame(drift_summary['drifted_features'])"
        ),
        nbf.v4.new_markdown_cell("## Шаг 05. Расчёт Fairness по признаку `sex` (`female` vs `male`)"),
        nbf.v4.new_code_cell(
            "fairness_df, fairness_summary = compute_fairness_by_sex(clean_eval)\n"
            "display(fairness_df.round(4))\n"
            "print('Сводка Fairness (baseline):')\n"
            "print(json.dumps(fairness_summary, indent=2, ensure_ascii=False))\n\n"
            "plot_fairness_by_sex(fairness_df, fairness_summary, ROOT / 'reports' / 'fairness_by_sex.png')\n"
            "display(Image(filename=str(ROOT / 'reports' / 'fairness_by_sex.png')))"
        ),
        nbf.v4.new_markdown_cell(
            "### Вывод по Fairness\n"
            "Несмотря на почти одинаковую общую точность (`Accuracy`: `0.898` у женщин и `0.892` у мужчин), детальный анализ по полу выявляет выраженное неравенство качества:\n"
            "- `F1-score` у женщин (`0.706`) заметно ниже, чем у мужчин (`0.914`).\n"
            "- `False Negative Rate (FNR)` у женщин (`0.250`) в **6 раз выше**, чем у мужчин (`0.040`) — модель чаще пропускает реальные случаи заболевания у женщин (из-за меньшей представленности женщин в обучающей выборке: 23.6% против 76.4%).\n"
            "- `Demographic Parity Difference = 0.475`, `Equalized Odds Difference = 0.210`.\n\n"
            "В продакшене такой перекос требует мониторинга групповых метрик (`heart_model_f1_by_sex`) и отдельной калибровки порогов классификации по группам."
        ),
        nbf.v4.new_markdown_cell(
            "## Шаг 06. Экспорт F1 в Prometheus и правило алерта\n\n"
            "Сервис `src/exporter.py` публикует метрики модели на `/metrics` (порт `8000`), а Prometheus (`:9090`) собирает их каждые 5 секунд и проверяет правила из `monitoring/alert_rules.yml`."
        ),
        nbf.v4.new_code_cell(
            "print((ROOT / 'monitoring' / 'alert_rules.yml').read_text(encoding='utf-8'))"
        ),
    ]

    out_path = root / "notebooks" / "heart_monitoring_demo.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out_path)
    return out_path


if __name__ == "__main__":
    p = build_notebook()
    print(f"Notebook written to {p}")
