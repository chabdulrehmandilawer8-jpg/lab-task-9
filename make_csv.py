from sklearn.datasets import load_breast_cancer
d = load_breast_cancer(as_frame=True)
df = d.frame.rename(columns={"target": "diagnosis"})
df["diagnosis"] = df["diagnosis"].map({0: "M", 1: "B"})
df.columns = [c.replace(" ", "_") for c in df.columns]
df.to_csv("breast_cancer_wisconsin.csv", index=False)
