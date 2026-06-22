import os
import yaml
import subprocess
import json
import optuna
import mlflow
import mlflow.xgboost
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from mlflow.tracking import MlflowClient
from datetime import datetime

def get_git_revision_hash() -> str:
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode('ascii').strip()
    except Exception:
        return "unknown"

def main():
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)['train']
    
    n_estimators_range = params.get('n_estimators_range', [50, 500])
    max_depth_range = params.get('max_depth_range', [3, 10])
    n_trials = 30
    
    train_df = pd.read_parquet('data/processed/train.parquet')
    val_df = pd.read_parquet('data/processed/val.parquet')
    
    target_col = 'label' if 'label' in train_df.columns else 'Label'
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_val = val_df.drop(columns=[target_col])
    y_val = val_df[target_col]
    
    def objective(trial):
        n_estimators = trial.suggest_int('n_estimators', n_estimators_range[0], n_estimators_range[1])
        max_depth = trial.suggest_int('max_depth', max_depth_range[0], max_depth_range[1])
        
        clf = XGBClassifier(n_estimators=n_estimators, max_depth=max_depth)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_val)
        return f1_score(y_val, preds)
        
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)
    
    best_params = study.best_params
    best_model = XGBClassifier(**best_params)
    best_model.fit(X_train, y_train)
    
    preds = best_model.predict(X_val)
    preds_proba = best_model.predict_proba(X_val)
    if preds_proba.shape[1] == 2:
        preds_proba = preds_proba[:, 1]
    
    f1 = f1_score(y_val, preds)
    precision = precision_score(y_val, preds)
    recall = recall_score(y_val, preds)
    try:
        roc_auc = roc_auc_score(y_val, preds_proba)
    except ValueError:
        roc_auc = 0.0
    
    os.makedirs('reports/figures', exist_ok=True)
    
    cm = confusion_matrix(y_val, preds)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title('Confusion Matrix')
    plt.savefig('reports/figures/confusion_matrix.png')
    plt.close()
    
    plt.figure()
    pd.Series(best_model.feature_importances_, index=X_train.columns).sort_values(ascending=False).plot(kind='bar')
    plt.title('Feature Importance')
    plt.tight_layout()
    plt.savefig('reports/figures/feature_importance.png')
    plt.close()
    
    metrics = {
        'f1': float(f1),
        'precision': float(precision),
        'recall': float(recall),
        'roc_auc': float(roc_auc)
    }
    
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment("anomaly-detection")
    
    with mlflow.start_run(run_name=f"xgb-trial-{datetime.now().strftime('%Y%m%d-%H%M%S')}") as run:
        mlflow.log_param("model_type", "xgboost")
        mlflow.log_params(best_params)
        mlflow.log_metric("f1", float(f1))
        mlflow.log_metric("precision", float(precision))
        mlflow.log_metric("recall", float(recall))
        mlflow.log_metric("roc_auc", float(roc_auc))
        mlflow.set_tag("git_sha", get_git_revision_hash())
        
        mlflow.log_artifact('reports/figures/confusion_matrix.png', 'figures')
        mlflow.log_artifact('reports/figures/feature_importance.png', 'figures')
        
        model_info = mlflow.xgboost.log_model(best_model, "model")
        
        client = MlflowClient()
        model_version = mlflow.register_model(model_info.model_uri, "anomaly-detector")
        client.set_registered_model_alias(
            name="anomaly-detector",
            alias="staging",
            version=model_version.version
        )
        
    print("✓ src/models/train.py complete")

if __name__ == '__main__':
    main()
