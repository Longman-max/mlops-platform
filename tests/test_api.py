import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

# Patch mlflow before importing app to mock during lifespan startup
patch_mlflow = patch("src.serving.app.mlflow")

@pytest.fixture(autouse=True)
def mock_mlflow():
    with patch_mlflow as mock:
        mock_client = MagicMock()
        mock_version = MagicMock()
        mock_version.version = "1"
        mock_client.get_latest_versions.return_value = [mock_version]
        mock.tracking.MlflowClient.return_value = mock_client
        
        mock_model = MagicMock()
        # Mock predict to return a list of classes
        mock_model.predict.return_value = [1]
        mock.pyfunc.load_model.return_value = mock_model
        
        yield mock

@pytest.fixture
def client():
    # Import inside fixture so patch takes effect before lifespan runs
    from src.serving.app import app
    with TestClient(app) as c:
        yield c

def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_version"] == "1"
    assert "uptime_seconds" in data

def test_predict(client):
    response = client.post("/predict", json={
        "feature1": 1.0,
        "feature2": 2.0,
        "feature3": 3.0
    })
    assert response.status_code == 200
    data = response.json()
    assert "score" in data
    assert "label" in data
    assert data["model_version"] == "1"

def test_predict_malformed(client):
    response = client.post("/predict", json={
        "feature1": 1.0,
        "feature2": 2.0
        # feature3 is missing
    })
    assert response.status_code == 422
