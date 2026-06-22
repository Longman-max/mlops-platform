# MLOps Platform

A comprehensive MLOps platform featuring data validation, model training via DVC pipelines, model registry with MLflow, real-time serving with Prometheus/Grafana monitoring, and an automated continuous retraining loop triggered by data drift detection.

## Quickstart

```bash
pip install uv
uv venv && source .venv/bin/activate
docker-compose up -d
```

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

## Drift and Retraining Flow

1. **Prediction Logging**: The FastAPI serving service logs all inputs and outputs to a [`predictions.jsonl`](predictions.jsonl) file.
2. **Drift Detection**: A cron job (`drift_cron` in docker-compose) periodically runs [`drift.py`](src/monitoring/drift.py), which compares the recent predictions (current data) against the original training dataset (reference data) using Evidently.
3. **Trigger**: If data drift is detected (or the drift score exceeds the threshold), [`drift.py`](src/monitoring/drift.py) invokes [`trigger.py`](src/monitoring/trigger.py).
4. **Retraining**: [`trigger.py`](src/monitoring/trigger.py) sends a `repository_dispatch` POST request to the GitHub API, kicking off the CI/CD retraining workflow. The model is automatically validated, retrained, evaluated, and deployed back to production.
