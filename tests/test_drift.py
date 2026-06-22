import numpy as np
import pandas as pd
from src.monitoring.drift import evaluate_drift

def test_drift_stable_data():
    np.random.seed(42)
    reference = pd.DataFrame({
        'feature1': np.random.normal(0, 1, 100),
        'feature2': np.random.normal(5, 2, 100)
    })
    
    current = pd.DataFrame({
        'feature1': np.random.normal(0, 1, 100),
        'feature2': np.random.normal(5, 2, 100)
    })
    
    drift_detected, drift_score = evaluate_drift(reference, current)
    assert drift_detected is False
    assert drift_score < 0.5

def test_drift_shifted_data():
    np.random.seed(42)
    reference = pd.DataFrame({
        'feature1': np.random.normal(0, 1, 100),
        'feature2': np.random.normal(5, 2, 100)
    })
    
    current = pd.DataFrame({
        'feature1': np.random.normal(3, 1, 100),
        'feature2': np.random.normal(11, 2, 100)
    })
    
    drift_detected, drift_score = evaluate_drift(reference, current)
    assert drift_detected is True
    assert drift_score > 0.5
