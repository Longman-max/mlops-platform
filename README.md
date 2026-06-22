# MLOps Platform

A comprehensive MLOps platform featuring data validation, model training via DVC pipelines,
model registry with MLflow, real-time serving with Prometheus/Grafana monitoring, and an
automated continuous retraining loop triggered by data drift detection.

---

## Architecture

```text
+-----------+        +-------------+        +-------------+
|           |        |             |        |             |
|   Data    +------->|   DVC       +------->|  MLflow     |
| Validation|        |   Pipeline  |        |  Registry   |
|           |        |             |        |             |
+-----------+        +------+------+        +------+------+
                            |                      |
                            |                      |
                            v                      v
+-----------+        +------+------+        +------+------+
|           |        |             |        |             |
|  Grafana  |<-------+ Prometheus  |<-------+  FastAPI    |
|  Dashbd   |        |             |        |  Serving    |
|           |        +-------------+        +------+------+
+-----------+                                      |
      ^                                            |
      |                 drift_score.txt            v
+-----+-----+        +-------------+        +------+------+
|           |        |             |        |             |
| GitHub    |<-------+  Trigger    |<-------+  Drift      |
| Actions   | (POST) |             |        |  Detection  |
| Retrain   |        |             |        |  (Cron)     |
+-----------+        +-------------+        +-------------+
```

---

## Screenshots

### Optuna Trials — Hyperparameter Search
```text
  (see Architecture: DVC Pipeline --> MLflow Registry)
        |
        v
```
![Optuna Trials](docs/screenshots/optuna_trials.png)
*30 Optuna trials searching n_estimators and max_depth, best F1 converging across trials*

---

### MLflow — Experiment Tracking & Model Registry
```text
  (see Architecture: MLflow Registry)
        |
        v
```
![MLflow Experiments](docs/screenshots/mlflow_experiments.png)
*anomaly-detection experiment with logged run, duration, source, and registered model link*

---

### Prometheus — Live Metrics Query
```text
  (see Architecture: Prometheus <-- FastAPI Serving)
        |
        v
```
![Prometheus Query](docs/screenshots/prometheus_query.png)
*`rate(http_requests_total[5m])` showing live POST /predict traffic*

---

### Grafana — Full Observability Dashboard
```text
  (see Architecture: Grafana <-- Prometheus)
        |
        v
```
![Grafana Dashboard](docs/screenshots/grafana_dashboard.png)
*Request rate, prediction score distribution, drift score gauge, and error rate panels*

---

## Quickstart

```bash
pip install uv
uv venv && source .venv/bin/activate
docker compose up -d
```

## Drift and Retraining Flow

1. **Prediction Logging** — FastAPI logs all inputs and outputs to [`predictions.jsonl`](predictions.jsonl).
2. **Drift Detection** — `drift_cron` runs [`drift.py`](src/monitoring/drift.py) every 6 hours,
   comparing recent predictions against the training distribution using Evidently AI.
3. **Trigger** — If drift score exceeds threshold (PSI > 0.25), [`trigger.py`](src/monitoring/trigger.py) fires.
4. **Retraining** — A `repository_dispatch` POST hits the GitHub API, kicking off the CI/CD
   pipeline. The model is retrained, evaluated against the current champion, and auto-deployed
   if it wins.