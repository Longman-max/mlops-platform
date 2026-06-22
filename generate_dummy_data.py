import pandas as pd
import numpy as np
import os

np.random.seed(42)
n_samples = 1000

data = {
    'feature1': np.random.randn(n_samples),
    'feature2': np.random.rand(n_samples) * 100,
    'feature3': np.random.randint(0, 10, n_samples),
    'label': np.random.randint(0, 2, n_samples)
}

df = pd.DataFrame(data)

os.makedirs('data/raw', exist_ok=True)
df.to_csv('data/raw/dataset.csv', index=False)
print("Dummy data generated at data/raw/dataset.csv")
