# inspect_train.py
# Safely read CSV with large fields and print label counts + top domains.
import csv, sys
import pandas as pd
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)  # 10 MB per field (raise if needed)

p = Path(r"C:\Projects\deepfake\data\text\train.csv")
if not p.exists():
    raise SystemExit(f"File not found: {p}")

print("Reading:", p)
# Use engine='python' (safer for huge quoted fields)
df = pd.read_csv(p, encoding='utf-8', engine='python')
print("Loaded rows:", len(df))
print("\nLabel counts (train):")
print(df['label'].value_counts(dropna=False))

if 'site_url' in df.columns:
    print("\nTop 10 domains in train:")
    print(df['site_url'].value_counts().head(10))

# also print per-class absolute counts and percents
print("\nPer-class percent (train):")
vc = df['label'].value_counts()
total = len(df)
for lab, cnt in vc.items():
    print(f"{lab}: {cnt} ({cnt/total*100:.2f}%)")
