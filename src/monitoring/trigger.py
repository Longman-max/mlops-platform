import os
import sys
import requests
from datetime import datetime

def trigger_retraining(drift_score: float):
    token = os.environ.get("GITHUB_TOKEN")
    repo = os.environ.get("GITHUB_REPO")
    
    if not token or not repo:
        print("Error: GITHUB_TOKEN and GITHUB_REPO must be set in environment.", file=sys.stderr)
        sys.exit(1)
        
    url = f"https://api.github.com/repos/{repo}/dispatches"
    headers = {
        "Accept": "application/vnd.github.v3+json",
        "Authorization": f"token {token}"
    }
    payload = {
        "event_type": "retrain",
        "client_payload": {
            "drift_score": drift_score,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
    }
    
    response = requests.post(url, headers=headers, json=payload)
    if response.status_code == 204:
        print("Successfully triggered retraining workflow.")
    else:
        print(f"Failed to trigger retraining: {response.status_code} - {response.text}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <drift_score>")
        sys.exit(1)
    
    try:
        score = float(sys.argv[1])
    except ValueError:
        print("Error: drift_score must be a float.", file=sys.stderr)
        sys.exit(1)
        
    trigger_retraining(score)
