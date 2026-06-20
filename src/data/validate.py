import argparse
import sys
import os
import pandas as pd
import great_expectations as gx

def validate(data_path: str):
    if os.path.isdir(data_path):
        import glob
        files = glob.glob(os.path.join(data_path, "*.csv"))
        if not files:
            print(f"No CSV files found in {data_path}")
            sys.exit(1)
        data_file = files[0]
    else:
        data_file = data_path

    df = pd.read_csv(data_file)

    context = gx.get_context(mode="ephemeral")
    datasource = context.sources.add_pandas("unsw_datasource")
    asset = datasource.add_dataframe_asset("unsw_asset")
    batch_request = asset.build_batch_request(dataframe=df)

    suite_name = "unsw_validation_suite"
    context.add_or_update_expectation_suite(expectation_suite_name=suite_name)

    validator = context.get_validator(
        batch_request=batch_request,
        expectation_suite_name=suite_name
    )

    expected_cols = list(df.columns)
    
    # 1. all expected columns present
    for col in expected_cols:
        validator.expect_column_to_exist(column=col)

    # 2. null rate < 1% per column
    for col in expected_cols:
        validator.expect_column_values_to_not_be_null(column=col, mostly=0.99)

    # 3. numeric features within mean±4std
    numeric_cols = df.select_dtypes(include=['number']).columns
    for col in numeric_cols:
        mean_val = df[col].mean()
        std_val = df[col].std()
        if pd.isna(std_val) or std_val == 0:
            std_val = 1e-5
        
        validator.expect_column_values_to_be_between(
            column=col,
            min_value=float(mean_val - 4 * std_val),
            max_value=float(mean_val + 4 * std_val)
        )

    # 4. class balance not exceeding 95/5
    target_col = 'label' if 'label' in expected_cols else ('Label' if 'Label' in expected_cols else None)
    if target_col and set(df[target_col].dropna().unique()).issubset({0, 1}):
        validator.expect_column_mean_to_be_between(
            column=target_col,
            min_value=0.05,
            max_value=0.95
        )

    validator.save_expectation_suite(discard_failed_expectations=False)

    checkpoint = context.add_or_update_checkpoint(
        name="unsw_checkpoint",
        validations=[{
            "batch_request": batch_request,
            "expectation_suite_name": suite_name
        }]
    )

    result = checkpoint.run()
    if not result["success"]:
        print("Data validation failed!")
        sys.exit(1)
    
    print("Data validation successful.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate dataset using Great Expectations")
    parser.add_argument("--data_path", type=str, required=True, help="Path to the raw data file or directory")
    args = parser.parse_args()
    validate(args.data_path)
