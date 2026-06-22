import os
import json
import time
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import mlflow
import os

# Override MLFLOW_TRACKING_URI if it's set to localhost, since in docker we must use mlflow:5000
if os.environ.get("MLFLOW_TRACKING_URI", "").startswith("http://localhost"):
    os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow:5000"
elif "MLFLOW_TRACKING_URI" not in os.environ:
    os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow:5000"

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])

from prometheus_fastapi_instrumentator import Instrumentator

from src.serving.metrics import (
    http_request_counter,
    latency_histogram,
    prediction_score_histogram,
    drift_score_gauge
)

MODEL_INFO: Dict[str, Any] = {
    "model": None,
    "version": None,
    "start_time": time.time()
}

class PredictionRequest(BaseModel):
    feature1: float
    feature2: float
    feature3: float

@asynccontextmanager
async def lifespan(app: FastAPI):
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    model_name = "anomaly-detector"
    
    try:
        client = mlflow.tracking.MlflowClient(tracking_uri)
        try:
            version_info = client.get_model_version_by_alias(model_name, "production")
            version = version_info.version
            model_uri = f"models:/{model_name}@production"
            
            model = mlflow.pyfunc.load_model(model_uri)
            
            MODEL_INFO["model"] = model
            MODEL_INFO["version"] = version
            print(f"Loaded {model_name} version {version}", flush=True)
        except Exception as e:
            print(f"No production model found in registry or failed to load: {e}", flush=True)
    except Exception as e:
        print(f"Failed to load model: {e}", flush=True)
        
    yield
    
    MODEL_INFO["model"] = None

app = FastAPI(lifespan=lifespan)

Instrumentator().instrument(app).expose(app)

@app.get("/health")
def health_check():
    if MODEL_INFO["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
        
    uptime = time.time() - MODEL_INFO["start_time"]
    return {
        "status": "ok",
        "model_version": MODEL_INFO["version"],
        "uptime_seconds": uptime
    }

@app.post("/predict")
def predict(req: PredictionRequest):
    if MODEL_INFO["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
        
    start_time = time.time()
    
    df = pd.DataFrame([req.model_dump()])
    model = MODEL_INFO["model"]
    
    preds = model.predict(df)
    label = int(preds[0])
    
    score = float(label)
    try:
        if hasattr(model, "_model_impl") and hasattr(model._model_impl, "predict_proba"):
            proba = model._model_impl.predict_proba(df)
            if len(proba[0]) == 2:
                score = float(proba[0][1])
            else:
                score = float(proba[0][0])
    except Exception:
        pass
        
    latency = time.time() - start_time
    latency_histogram.labels(method="POST", endpoint="/predict").observe(latency)
    http_request_counter.labels(method="POST", endpoint="/predict", status="200").inc()
    prediction_score_histogram.observe(score)
    
    prediction_record = {
        "input": req.model_dump(),
        "score": score,
        "label": label,
        "model_version": MODEL_INFO["version"]
    }
    
    log_file = "predictions.jsonl"
    tmp_path = f"predictions_{uuid.uuid4().hex}.jsonl.tmp"
    
    if os.path.exists(log_file):
        shutil.copy2(log_file, tmp_path)
    with open(tmp_path, "a") as f:
        f.write(json.dumps(prediction_record) + "\n")
    os.rename(tmp_path, log_file)
    
    return {
        "score": score,
        "label": label,
        "model_version": MODEL_INFO["version"]
    }
