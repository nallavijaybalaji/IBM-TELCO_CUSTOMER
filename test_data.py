import pandas as pd
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "WA_Fn-UseC_-Telco-Customer-Churn.csv")

df = pd.read_csv(csv_path)
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)
print("\nTotalCharges unique values (first 20):")
print(df['TotalCharges'].head(20))
print("\nChecking for empty strings in TotalCharges:")
print("Number of empty strings:", (df['TotalCharges'] == ' ').sum())
