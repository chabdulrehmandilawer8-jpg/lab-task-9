from pprint import pprint
import pandas as pd

pd.set_option("display.width", 95)
pd.set_option("display.max_columns", None)

df = pd.read_csv("breast_cancer_wisconsin.csv")

print("df.head()")
print(df.head())
print("\ndf.tail()")
print(df.tail())
print("\ndf.shape:", df.shape)
print("\ndf.columns:")
print(df.columns)

target = "diagnosis"
features = [c for c in df.columns if c != target]
print("\nPrediction target:", target)
print("Number of candidate features:", len(features))
pprint(features, width=95, compact=True)
print("\nTarget counts:")
print(df[target].value_counts().to_string())
print("\nMissing values:", int(df.isna().sum().sum()))
