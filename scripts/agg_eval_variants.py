#!/usr/bin/env python3
"""
agg_eval_variants.py
Evaluate multiple aggregation strategies (mean, median, max, 90th percentile)
on per-image deepfake predictions.
"""

import pandas as pd, numpy as np, json, argparse
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, accuracy_score

p = argparse.ArgumentParser()
p.add_argument('--per_image', required=True, help='Path to per-image predictions CSV')
p.add_argument('--manifest', required=True, help='Path to video manifest CSV')
p.add_argument('--out', default='outputs_faces_v3/agg_results.json', help='Output JSON file')
args = p.parse_args()

print(f"Loading per-image predictions: {args.per_image}")
perimg = pd.read_csv(args.per_image)
print(f"Loaded {len(perimg)} frame predictions.")

man = pd.read_csv(args.manifest)[['video_id','label']]
df = perimg.groupby('video_id')['prob'].apply(list).reset_index().merge(man, on='video_id', how='left')

def aggregate(arr, mode):
    arr = np.array(arr)
    if mode == 'mean': return arr.mean()
    if mode == 'median': return np.median(arr)
    if mode == 'max': return arr.max()
    if mode == 'p90': return np.percentile(arr, 90)
    return arr.mean()

methods = ['mean','median','max','p90']
results = {}

for m in methods:
    df['agg_prob'] = df['prob'].apply(lambda x: aggregate(x, m))
    y = df['label'].apply(lambda s: 1 if str(s).lower() in ('fake','manipulated','1','true') else 0).values
    probs = df['agg_prob'].astype(float).values
    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(y, preds)
    p_, r, f, _ = precision_recall_fscore_support(y, preds, average='binary', zero_division=0)
    try:
        auc = roc_auc_score(y, probs)
    except Exception:
        auc = None
    results[m] = {
        "accuracy": acc,
        "precision": float(p_),
        "recall": float(r),
        "f1": float(f),
        "roc_auc": auc,
        "n_videos": len(df)
    }

with open(args.out, 'w') as f:
    json.dump(results, f, indent=2)

print("\nResults:")
print(json.dumps(results, indent=2))
print(f"\nSaved to {args.out}")
