import json
import argparse
import sys
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

def evaluate_drift(reference_data: pd.DataFrame, current_data: pd.DataFrame):
    drift_report = Report(metrics=[DataDriftPreset()])
    drift_report.run(reference_data=reference_data, current_data=current_data)
    
    report_dict = drift_report.as_dict()
    metrics = report_dict['metrics']
    dataset_drift_metric = next(m for m in metrics if m['metric'] == 'DatasetDriftMetric')
    
    drift_detected = dataset_drift_metric['result']['dataset_drift']
    drift_score = dataset_drift_metric['result']['share_of_drifted_columns']
    return drift_detected, drift_score

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-size", type=int, default=500, help="Number of recent predictions to evaluate")
    parser.add_argument("--threshold", type=float, default=0.5, help="Drift score threshold")
    args = parser.parse_args()

    try:
        reference_data = pd.read_parquet("data/processed/train.parquet")
    except FileNotFoundError:
        print("Reference data not found. Run training first.", file=sys.stderr)
        sys.exit(1)
    
    predictions_path = "predictions.jsonl"
    try:
        with open(predictions_path, "r") as f:
            lines = f.readlines()
            
        recent_lines = lines[-args.window_size:]
        records = [json.loads(line) for line in recent_lines]
        current_data = pd.DataFrame(records)
    except FileNotFoundError:
        print(f"File {predictions_path} not found.", file=sys.stderr)
        sys.exit(1)
        
    columns_to_check = list(set(reference_data.columns).intersection(set(current_data.columns)))
    
    drift_detected, drift_score = evaluate_drift(
        reference_data[columns_to_check], 
        current_data[columns_to_check]
    )
    
    with open("drift_score.txt", "w") as f:
        f.write(str(drift_score))
        
    print("=== Drift Summary ===")
    print(f"Window Size    : {len(current_data)}")
    print(f"Drift Score    : {drift_score:.4f}")
    print(f"Drift Detected : {drift_detected}")
    print("=====================")
    
    if drift_score >= args.threshold:
        drift_detected = True
        
    if drift_detected:
        print("Drift detected! Triggering retraining...")
        from src.monitoring.trigger import trigger_retraining
        trigger_retraining(drift_score)
        sys.exit(1)

if __name__ == "__main__":
    main()
