"""
Шаг 06: Prometheus HTTP-экспортер метрик качества (F1), дрифта и fairness модели CatBoost.

Отдаёт:
  - GET  /metrics        — метрики в формате Prometheus
  - GET  /               — интерактивная панель управления режимом потока (healthy / drifted)
  - GET  /status         — JSON со значениями текущих метрик и полученных алертов
  - POST /mode/healthy   — переключить поток на референсные (чистые) данные
  - POST /mode/drifted   — переключить поток на данные с дрифтом (age +5 лет + сдвиг классов)
  - POST /alert-webhook  — приёмник вебхуков от Alertmanager
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

TARGET_COL = "target"
SEX_COL = "sex"

# --- Регистрация метрик Prometheus ---
MODEL_F1 = Gauge(
    "heart_model_f1_score",
    "Current F1-score of Heart Disease CatBoost model on sliding batch",
)
MODEL_ROC_AUC = Gauge(
    "heart_model_roc_auc",
    "Current ROC-AUC of Heart Disease CatBoost model on sliding batch",
)
MODEL_ACCURACY = Gauge(
    "heart_model_accuracy",
    "Current Accuracy of Heart Disease CatBoost model on sliding batch",
)
MODEL_F1_BY_SEX = Gauge(
    "heart_model_f1_by_sex",
    "Current F1-score grouped by biological sex",
    ["sex"],
)
FAIRNESS_F1_GAP = Gauge(
    "heart_fairness_f1_gap_by_sex",
    "F1-score difference (female - male) measuring predictive performance parity",
)
FAIRNESS_DP_DIFF = Gauge(
    "heart_fairness_demographic_parity_diff",
    "Absolute Demographic Parity difference between female and male groups",
)
FEATURE_AGE_MEAN = Gauge(
    "heart_feature_age_mean",
    "Mean patient age in the current batch",
)
POSITIVE_TARGET_RATE = Gauge(
    "heart_positive_target_rate",
    "Share of positive Heart Disease cases (target=1) in current batch",
)
DATA_DRIFT_DETECTED = Gauge(
    "heart_data_drift_detected",
    "Binary flag: 1 if statistical data drift is detected on batch, else 0",
)
DATA_DRIFT_SHARE = Gauge(
    "heart_data_drift_share",
    "Fraction of numeric features exhibiting statistically significant drift (KS p < 0.05)",
)
BATCHES_TOTAL = Counter(
    "heart_batches_processed_total",
    "Total number of inference batches evaluated by monitoring exporter",
    ["mode"],
)


class MonitoringState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.mode: str = os.getenv("INITIAL_MODE", "healthy")
        self.auto_drift_after_sec: int = int(os.getenv("AUTO_DRIFT_AFTER_SEC", "35"))
        self.manual_override: bool = False
        self.started_at: float = time.time()
        self.rng = np.random.default_rng(42)
        self.latest_snapshot: dict[str, Any] = {}
        self.recent_alerts: list[dict[str, Any]] = []

        ref_path = DATA_DIR / "reference.csv"
        drift_path = DATA_DIR / "current_drifted.csv"
        eval_clean_path = DATA_DIR / "current_clean.csv"
        model_path = MODELS_DIR / "catboost_heart.cbm"

        if not ref_path.exists() or not drift_path.exists() or not model_path.exists():
            raise FileNotFoundError(
                "Не найдены артефакты data/ или models/. Сначала запустите: python -m src.pipeline"
            )

        self.reference_df = pd.read_csv(ref_path)
        self.clean_eval_df = (
            pd.read_csv(eval_clean_path) if eval_clean_path.exists() else self.reference_df.copy()
        )
        self.drifted_df = pd.read_csv(drift_path)

        drop_cols = {TARGET_COL, "prediction", "prediction_proba"}
        self.feature_cols = [c for c in self.reference_df.columns if c not in drop_cols]
        self.numeric_cols = [
            c
            for c in self.feature_cols
            if pd.api.types.is_numeric_dtype(self.reference_df[c]) and c != SEX_COL
        ]

        self.model = CatBoostClassifier()
        self.model.load_model(str(model_path))

    def set_mode(self, mode: str, manual: bool = True) -> None:
        with self.lock:
            self.mode = mode
            if manual:
                self.manual_override = True

    def record_alert(self, payload: dict[str, Any]) -> None:
        with self.lock:
            for alert in payload.get("alerts", []):
                entry = {
                    "received_at": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                    "status": alert.get("status", "unknown"),
                    "alertname": alert.get("labels", {}).get("alertname", "unknown"),
                    "severity": alert.get("labels", {}).get("severity", "info"),
                    "summary": alert.get("annotations", {}).get("summary", ""),
                    "description": alert.get("annotations", {}).get("description", ""),
                }
                self.recent_alerts.insert(0, entry)
            self.recent_alerts = self.recent_alerts[:15]

    def evaluate_step(self) -> dict[str, Any]:
        with self.lock:
            elapsed = time.time() - self.started_at
            if (
                not self.manual_override
                and self.auto_drift_after_sec > 0
                and elapsed >= self.auto_drift_after_sec
                and self.mode == "healthy"
            ):
                self.mode = "drifted"
            current_mode = self.mode

        source_df = self.clean_eval_df if current_mode == "healthy" else self.drifted_df
        sample_size = min(len(source_df), max(140, int(len(source_df) * 0.85)))
        idx = self.rng.choice(len(source_df), size=sample_size, replace=True)
        batch = source_df.iloc[idx].reset_index(drop=True)

        X_batch = batch[self.feature_cols]
        y_true = batch[TARGET_COL].astype(int).to_numpy()
        y_pred = self.model.predict(X_batch).astype(int).ravel()
        y_proba = self.model.predict_proba(X_batch)[:, 1]

        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        acc = float(accuracy_score(y_true, y_pred))
        try:
            auc = float(roc_auc_score(y_true, y_proba))
        except ValueError:
            auc = 0.5

        # Групповые метрики по полу (sex: female / male или 0 / 1)
        sex_series = batch[SEX_COL].astype(str).str.lower()
        female_mask = sex_series.isin(["female", "f", "0"])
        male_mask = ~female_mask

        f1_female = (
            float(f1_score(y_true[female_mask], y_pred[female_mask], zero_division=0))
            if female_mask.sum() > 2
            else f1
        )
        f1_male = (
            float(f1_score(y_true[male_mask], y_pred[male_mask], zero_division=0))
            if male_mask.sum() > 2
            else f1
        )
        pos_rate_female = float(y_pred[female_mask].mean()) if female_mask.sum() > 0 else 0.0
        pos_rate_male = float(y_pred[male_mask].mean()) if male_mask.sum() > 0 else 0.0
        dp_diff = abs(pos_rate_female - pos_rate_male)
        f1_gap = f1_female - f1_male

        # Проверка статистического дрифта (KS-тест по числовым признакам относительно reference)
        drifted_features = 0
        for col in self.numeric_cols:
            stat_res = ks_2samp(self.reference_df[col].dropna(), batch[col].dropna())
            if stat_res.pvalue < 0.05:
                drifted_features += 1
        drift_share = drifted_features / max(1, len(self.numeric_cols))
        drift_flag = 1.0 if drift_share >= 0.2 or drifted_features >= 2 else 0.0

        age_mean = float(batch["age"].mean())
        pos_target_rate = float(y_true.mean())

        # Обновление Prometheus Gauges / Counters
        MODEL_F1.set(f1)
        MODEL_ROC_AUC.set(auc)
        MODEL_ACCURACY.set(acc)
        MODEL_F1_BY_SEX.labels(sex="female").set(f1_female)
        MODEL_F1_BY_SEX.labels(sex="male").set(f1_male)
        FAIRNESS_F1_GAP.set(f1_gap)
        FAIRNESS_DP_DIFF.set(dp_diff)
        FEATURE_AGE_MEAN.set(age_mean)
        POSITIVE_TARGET_RATE.set(pos_target_rate)
        DATA_DRIFT_DETECTED.set(drift_flag)
        DATA_DRIFT_SHARE.set(drift_share)
        BATCHES_TOTAL.labels(mode=current_mode).inc()

        snapshot = {
            "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
            "mode": current_mode,
            "f1_score": round(f1, 4),
            "roc_auc": round(auc, 4),
            "accuracy": round(acc, 4),
            "f1_female": round(f1_female, 4),
            "f1_male": round(f1_male, 4),
            "fairness_dp_diff": round(dp_diff, 4),
            "age_mean": round(age_mean, 2),
            "positive_target_rate": round(pos_target_rate, 4),
            "drift_share": round(drift_share, 4),
            "drift_detected": int(drift_flag),
        }
        with self.lock:
            self.latest_snapshot = snapshot
        return snapshot


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8" />
  <title>Heart Disease ML Monitoring Exporter</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 32px; }
    .container { max-width: 920px; margin: 0 auto; }
    h1 { font-size: 24px; margin-bottom: 6px; }
    .sub { color: #94a3b8; margin-bottom: 24px; font-size: 14px; }
    .badge { display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 600; font-size: 13px; }
    .healthy { background: #064e3b; color: #6ee7b7; }
    .drifted { background: #7f1d1d; color: #fca5a5; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin: 20px 0; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }
    .label { color: #94a3b8; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }
    .val { font-size: 26px; font-weight: 700; margin-top: 6px; }
    .danger { color: #f87171; }
    .ok { color: #34d399; }
    .btns { display: flex; gap: 12px; margin: 20px 0; flex-wrap: wrap; }
    button, a.link-btn { cursor: pointer; border: none; border-radius: 8px; padding: 10px 16px; font-weight: 600; font-size: 14px; text-decoration: none; }
    .btn-ok { background: #059669; color: white; }
    .btn-drift { background: #dc2626; color: white; }
    .link-btn { background: #334155; color: #e2e8f0; }
    table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #334155; }
    th { color: #94a3b8; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Heart Disease CatBoost — Prometheus ML Exporter</h1>
    <div class="sub">Экспорт F1-score, Data Drift и Fairness по признаку sex в Prometheus + приём вебхуков Alertmanager</div>
    <div>Текущий режим потока: <span id="modeBadge" class="badge">загрузка...</span></div>

    <div class="btns">
      <button class="btn-ok" onclick="switchMode('healthy')">Подать чистый поток (Baseline)</button>
      <button class="btn-drift" onclick="switchMode('drifted')">Включить дрифт (Age +5 лет & сдвиг классов)</button>
      <a class="link-btn" href="/metrics" target="_blank">Открыть /metrics</a>
      <a class="link-btn" href="http://localhost:9090/alerts" target="_blank">Prometheus Alerts (:9090)</a>
      <a class="link-btn" href="http://localhost:9093" target="_blank">Alertmanager (:9093)</a>
    </div>

    <div class="grid">
      <div class="card"><div class="label">F1-Score (порог ≥ 0.78)</div><div class="val" id="f1">-</div></div>
      <div class="card"><div class="label">ROC-AUC</div><div class="val" id="auc">-</div></div>
      <div class="card"><div class="label">Средний возраст (age)</div><div class="val" id="age">-</div></div>
      <div class="card"><div class="label">Доля класса 1 (target)</div><div class="val" id="pos">-</div></div>
      <div class="card"><div class="label">F1 Female / Male</div><div class="val" id="sexF1" style="font-size:20px">-</div></div>
      <div class="card"><div class="label">Доля признаков с дрифтом</div><div class="val" id="drift">-</div></div>
    </div>

    <div class="card">
      <div class="label">Последние уведомления от Alertmanager (/alert-webhook)</div>
      <table>
        <thead><tr><th>Время</th><th>Статус</th><th>Алерт</th><th>Описание</th></tr></thead>
        <tbody id="alertsBody"><tr><td colspan="4">Пока уведомлений нет</td></tr></tbody>
      </table>
    </div>
  </div>
  <script>
    async function switchMode(m) {
      await fetch('/mode/' + m, { method: 'POST' });
      await refresh();
    }
    async function refresh() {
      const res = await fetch('/status');
      const data = await res.json();
      const s = data.snapshot || {};
      const badge = document.getElementById('modeBadge');
      badge.textContent = s.mode === 'drifted' ? 'DRIFTED (Дрифт активен)' : 'HEALTHY (Референсный поток)';
      badge.className = 'badge ' + (s.mode === 'drifted' ? 'drifted' : 'healthy');

      const f1El = document.getElementById('f1');
      f1El.textContent = s.f1_score ?? '-';
      f1El.className = 'val ' + ((s.f1_score ?? 1) < 0.78 ? 'danger' : 'ok');

      document.getElementById('auc').textContent = s.roc_auc ?? '-';
      document.getElementById('age').textContent = (s.age_mean ?? '-') + ' лет';
      document.getElementById('pos').textContent = s.positive_target_rate !== undefined ? (s.positive_target_rate * 100).toFixed(1) + '%' : '-';
      document.getElementById('sexF1').textContent = (s.f1_female ?? '-') + ' / ' + (s.f1_male ?? '-');
      const driftEl = document.getElementById('drift');
      driftEl.textContent = s.drift_share !== undefined ? (s.drift_share * 100).toFixed(0) + '%' : '-';
      driftEl.className = 'val ' + (s.drift_detected ? 'danger' : 'ok');

      const alerts = data.recent_alerts || [];
      const tbody = document.getElementById('alertsBody');
      if (alerts.length === 0) {
        tbody.innerHTML = '<tr><td colspan="4" style="color:#64748b">Ожидание срабатывания правил Prometheus...</td></tr>';
      } else {
        tbody.innerHTML = alerts.map(a =>
          `<tr><td>${a.received_at}</td><td><b>${a.status.toUpperCase()}</b></td><td>${a.alertname}</td><td>${a.description || a.summary}</td></tr>`
        ).join('');
      }
    }
    refresh();
    setInterval(refresh, 3000);
  </script>
</body>
</html>
"""


def make_handler(state: MonitoringState):
    class ExporterHandler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/metrics":
                payload = generate_latest()
                self._send(200, payload, CONTENT_TYPE_LATEST)
            elif self.path == "/status":
                with state.lock:
                    data = {
                        "snapshot": state.latest_snapshot,
                        "recent_alerts": state.recent_alerts,
                    }
                self._send(200, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
            elif self.path in ("/", "/index.html"):
                self._send(200, DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._send(404, b"Not Found", "text/plain; charset=utf-8")

        def do_POST(self) -> None:
            if self.path == "/mode/healthy":
                state.set_mode("healthy", manual=True)
                snap = state.evaluate_step()
                self._send(200, json.dumps(snap).encode("utf-8"), "application/json")
            elif self.path == "/mode/drifted":
                state.set_mode("drifted", manual=True)
                snap = state.evaluate_step()
                self._send(200, json.dumps(snap).encode("utf-8"), "application/json")
            elif self.path == "/alert-webhook":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    state.record_alert(payload)
                except json.JSONDecodeError:
                    pass
                self._send(200, b'{"ok": true}', "application/json")
            else:
                self._send(404, b"Not Found", "text/plain")

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return ExporterHandler


def background_loop(state: MonitoringState, interval_sec: int) -> None:
    while True:
        try:
            snap = state.evaluate_step()
            print(
                f"[{snap['timestamp']}] mode={snap['mode']:<7} | "
                f"F1={snap['f1_score']:.3f} | AUC={snap['roc_auc']:.3f} | "
                f"age_mean={snap['age_mean']:.1f} | drift_share={snap['drift_share']:.2f}",
                flush=True,
            )
        except Exception as exc:
            print(f"[exporter] error updating metrics: {exc}", flush=True)
        time.sleep(interval_sec)


def main() -> None:
    port = int(os.getenv("EXPORTER_PORT", "8000"))
    interval_sec = int(os.getenv("UPDATE_INTERVAL_SEC", "5"))

    state = MonitoringState()
    state.evaluate_step()

    worker = threading.Thread(target=background_loop, args=(state, interval_sec), daemon=True)
    worker.start()

    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(state))
    print(f"Prometheus ML Exporter запущен: http://localhost:{port} (метрики: http://localhost:{port}/metrics)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановка экспортера...", flush=True)
        server.server_close()


if __name__ == "__main__":
    main()
