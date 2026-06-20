import argparse
import yaml
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def preprocess(data_path: str, params_path: str, output_dir: str):
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)["preprocess"]
        
    test_size = params["test_size"]
    val_size = params["val_size"]
    random_seed = params["random_seed"]
    
    if os.path.isdir(data_path):
        import glob
        files = glob.glob(os.path.join(data_path, "*.csv"))
        if not files:
            raise ValueError(f"No CSV files found in {data_path}")
        data_file = files[0]
    else:
        data_file = data_path
        
    df = pd.read_csv(data_file)
    
    temp_size = test_size + val_size
    train_df, temp_df = train_test_split(df, test_size=temp_size, random_state=random_seed)
    
    test_ratio = test_size / temp_size
    val_df, test_df = train_test_split(temp_df, test_size=test_ratio, random_state=random_seed)
    
    numeric_cols = df.select_dtypes(include=['number']).columns
    if 'label' in numeric_cols:
        numeric_cols = numeric_cols.drop('label')
    elif 'Label' in numeric_cols:
        numeric_cols = numeric_cols.drop('Label')
        
    scaler = StandardScaler()
    train_df[numeric_cols] = scaler.fit_transform(train_df[numeric_cols])
    val_df[numeric_cols] = scaler.transform(val_df[numeric_cols])
    test_df[numeric_cols] = scaler.transform(test_df[numeric_cols])
    
    os.makedirs(output_dir, exist_ok=True)
    
    train_df.to_parquet(os.path.join(output_dir, "train.parquet"), index=False)
    val_df.to_parquet(os.path.join(output_dir, "val.parquet"), index=False)
    test_df.to_parquet(os.path.join(output_dir, "test.parquet"), index=False)
    
    print("Preprocessing completed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess dataset")
    parser.add_argument("--data_path", type=str, required=True, help="Path to raw data")
    parser.add_argument("--params_path", type=str, default="params.yaml", help="Path to params.yaml")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for processed data")
    args = parser.parse_args()
    
    preprocess(args.data_path, args.params_path, args.output_dir)
