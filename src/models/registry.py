import json
import mlflow
from mlflow.tracking import MlflowClient

def main():
    model_name = "anomaly-detector"
    client = MlflowClient()
    
    staging_versions = client.get_latest_versions(model_name, stages=["Staging"])
    if not staging_versions:
        print("No Staging model found. Exiting.")
        return
    staging_version = staging_versions[0]
    
    prod_versions = client.get_latest_versions(model_name, stages=["Production"])
    
    staging_run = client.get_run(staging_version.run_id)
    comparison = {
        "staging_version": staging_version.version,
        "staging_metrics": staging_run.data.metrics,
        "production_version": None,
        "production_metrics": None
    }
    
    if prod_versions:
        prod_version = prod_versions[0]
        prod_run = client.get_run(prod_version.run_id)
        comparison["production_version"] = prod_version.version
        comparison["production_metrics"] = prod_run.data.metrics
        
        print(f"Archiving Production version {prod_version.version}")
        client.transition_model_version_stage(
            name=model_name,
            version=prod_version.version,
            stage="Archived"
        )
        
    print(f"Promoting Staging version {staging_version.version} to Production")
    client.transition_model_version_stage(
        name=model_name,
        version=staging_version.version,
        stage="Production"
    )
    
    report_path = "comparison_report.json"
    with open(report_path, "w") as f:
        json.dump(comparison, f, indent=4)
        
    client.log_artifact(staging_version.run_id, report_path)
    
    print("✓ src/models/registry.py complete")

if __name__ == '__main__':
    main()
