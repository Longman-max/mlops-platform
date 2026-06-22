import json
import mlflow
from mlflow.tracking import MlflowClient

def main():
    model_name = "anomaly-detector"
    client = MlflowClient()
    
    try:
        staging_version = client.get_model_version_by_alias(model_name, "staging")
    except Exception:
        print("No Staging model found. Exiting.")
        return
    
    try:
        prod_version = client.get_model_version_by_alias(model_name, "production")
    except Exception:
        prod_version = None
    
    staging_run = client.get_run(staging_version.run_id)
    comparison = {
        "staging_version": staging_version.version,
        "staging_metrics": staging_run.data.metrics,
        "production_version": None,
        "production_metrics": None
    }
    
    if prod_version:
        prod_run = client.get_run(prod_version.run_id)
        comparison["production_version"] = prod_version.version
        comparison["production_metrics"] = prod_run.data.metrics
        
        print(f"Archiving Production version {prod_version.version}")
        client.set_registered_model_alias(
            name=model_name,
            alias="archived",
            version=prod_version.version
        )
        
    print(f"Promoting Staging version {staging_version.version} to Production")
    client.set_registered_model_alias(
        name=model_name,
        alias="production",
        version=staging_version.version
    )
    
    report_path = "comparison_report.json"
    with open(report_path, "w") as f:
        json.dump(comparison, f, indent=4)
        
    client.log_artifact(staging_version.run_id, report_path)
    
    print("✓ src/models/registry.py complete")

if __name__ == '__main__':
    main()
