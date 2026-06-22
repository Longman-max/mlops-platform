import mlflow
from mlflow.tracking import MlflowClient
import os
import json
from datetime import datetime

def promote_to_production():
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    model_name = "anomaly-detector"

    # Get challenger — model with alias 'staging'
    try:
        staging_version = client.get_model_version_by_alias(model_name, "staging")
    except Exception:
        print("No staging model found. Exiting.")
        exit(1)

    challenger_version = staging_version.version

    # Get current production version if it exists
    try:
        production_version = client.get_model_version_by_alias(model_name, "production")
        previous_version = production_version.version
    except Exception:
        previous_version = None

    # Promote challenger to production
    client.set_registered_model_alias(model_name, "production", challenger_version)
    print(f"Promoted version {challenger_version} to production alias.")

    # Archive previous production by removing its production alias reference
    # and tagging it as archived
    if previous_version and previous_version != challenger_version:
        client.set_model_version_tag(model_name, previous_version, "status", "archived")
        print(f"Archived previous production version {previous_version}.")

    # Remove staging alias from challenger now that it's in production
    client.delete_registered_model_alias(model_name, "staging")
    print(f"Removed staging alias from version {challenger_version}.")

    # Log comparison report as artifact
    report = {
        "promoted_version": challenger_version,
        "previous_version": previous_version,
        "promoted_at": datetime.utcnow().isoformat(),
    }
    report_path = "reports/promotion_report.json"
    os.makedirs("reports", exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"✓ registry.py complete — version {challenger_version} is now production.")

if __name__ == "__main__":
    promote_to_production()
