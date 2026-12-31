
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/raw/malicious_urls.csv")

print("\nFIRST 5 RECORDS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

print("\nCLASS DISTRIBUTION")
print(df.iloc[:, 1].value_counts())
