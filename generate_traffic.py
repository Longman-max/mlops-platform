import requests
import pandas as pd
import time
import random

def main():
    print("Loading data...")
    df = pd.read_parquet("data/processed/test.parquet")
    url = "http://localhost:8000/predict"
    
    print(f"Sending requests to {url}...")
    success_count = 0
    error_count = 0
    
    for i in range(200):
        # Pick a random row and drop the label column
        row = df.iloc[random.randint(0, len(df)-1)].drop("label").to_dict()
        
        try:
            r = requests.post(url, json=row, timeout=2)
            if r.status_code == 200:
                success_count += 1
                if i % 10 == 0:
                    print(f"Request {i}: {r.json()}")
            else:
                error_count += 1
                print(f"Request {i} failed with status {r.status_code}: {r.text}")
        except Exception as e:
            error_count += 1
            print(f"Request {i} failed: {e}")
            
        time.sleep(0.1) # Sleep to spread out requests
        
    print(f"Finished. Success: {success_count}, Errors: {error_count}")

if __name__ == "__main__":
    main()
