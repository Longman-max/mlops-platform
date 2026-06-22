import sys
import pandas as pd
from sklearn.metrics import f1_score, precision_score
import mlflow
from mlflow.tracking import MlflowClient

def get_model(name, alias):
    try:
        return mlflow.xgboost.load_model(f"models:/{name}@{alias}")
    except Exception:
        return None

import os

def main():
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    
    test_df = pd.read_parquet('data/processed/test.parquet')
    target_col = 'label' if 'label' in test_df.columns else 'Label'
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]
    
    challenger = get_model("anomaly-detector", "staging")
    if not challenger:
        print("No challenger found")
        sys.exit(1)
        
    champion = get_model("anomaly-detector", "production")
    
    challenger_preds = challenger.predict(X_test)
    challenger_f1 = f1_score(y_test, challenger_preds)
    challenger_prec = precision_score(y_test, challenger_preds)
    
    if not champion:
        print("No champion found — auto-promoting.")
        print("✓ src/models/evaluate.py complete")
        sys.exit(0)
        
    champion_preds = champion.predict(X_test)
    champion_f1 = f1_score(y_test, champion_preds)
    champion_prec = precision_score(y_test, champion_preds)
    
    print("Comparison Table:")
    print("-" * 45)
    print(f"| {'Metric':<10} | {'Challenger':<12} | {'Champion':<12} |")
    print("-" * 45)
    print(f"| {'F1 Score':<10} | {challenger_f1:<12.4f} | {champion_f1:<12.4f} |")
    print(f"| {'Precision':<10} | {challenger_prec:<12.4f} | {champion_prec:<12.4f} |")
    print("-" * 45)
    
    if challenger_f1 < champion_f1:
        print("Challenger F1 is lower than Champion. Rejecting.")
        sys.exit(1)
        
    if challenger_prec < 0.80:
        print("Challenger precision is below 0.80. Rejecting.")
        sys.exit(1)

    print("✓ src/models/evaluate.py complete")

if __name__ == '__main__':
    main()
