# scripts/inspect_results.py
import pandas as pd, numpy as np, os
from sklearn.metrics import confusion_matrix, classification_report
from collections import defaultdict

fn = "scores.csv"   # produced earlier
df = pd.read_csv(fn, header=None, names=["path","score","label"])
df["pred"] = (df["score"] >= 0.5).astype(int)   # default threshold 0.5

# confusion matrix
cm = confusion_matrix(df.label, df.pred)
print("Confusion matrix (rows=true, cols=pred):\n", cm)
print("\nClassification report:\n", classification_report(df.label, df.pred, digits=4))

# top / bottom examples
top_k = df.sort_values("score", ascending=False).head(5)
bot_k = df.sort_values("score", ascending=True).head(5)
print("\nTop 5 most-fake (score,label,path):")
print(top_k[["score","label","path"]].to_string(index=False))
print("\nTop 5 most-real (score,label,path):")
print(bot_k[["score","label","path"]].to_string(index=False))

# Save lists
top_k.to_csv("top5_most_fake.csv", index=False)
bot_k.to_csv("top5_most_real.csv", index=False)
print("\nSaved top/bottom CSVs: top5_most_fake.csv, top5_most_real.csv")
