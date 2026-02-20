#!/usr/bin/env python3
# diagnose_val.py
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score

per_path = 'outputs_faces_v3/per_image_preds_val.csv'
agg_out = 'outputs_faces_v3/video_level_preds_val_max.csv'
manifest_path = 'data/video_index.csv'

print("Loading per-image preds:", per_path)
per = pd.read_csv(per_path)

print("Aggregating by video (max)...")
agg = per.groupby('video_id')['prob'].agg(['max']).reset_index().rename(columns={'max':'mean_prob'})
print("Saving aggregated to", agg_out)
agg.to_csv(agg_out, index=False)

print("Loading manifest and merging...")
man = pd.read_csv(manifest_path)[['video_id','label']]
merged = pd.merge(agg, man, on='video_id', how='left')

merged['label_bin'] = merged['label'].apply(lambda x: 1 if str(x).lower() in ('fake','manipulated','1','true') else 0)

probs = merged['mean_prob'].astype(float).values
preds = (probs >= 0.5).astype(int)

print("n videos:", len(merged))
print("\nLabel counts on merged:")
print(merged['label'].value_counts())

print("\nConfusion matrix (rows=true 0->real,1->fake):")
print(confusion_matrix(merged['label_bin'], preds).tolist())

print("\nPrecision, Recall, F1:")
print(precision_score(merged['label_bin'], preds, zero_division=0),
      recall_score(merged['label_bin'], preds, zero_division=0),
      f1_score(merged['label_bin'], preds, zero_division=0))

try:
    auc = roc_auc_score(merged['label_bin'], probs)
    print("\nROC AUC:", auc)
except Exception as e:
    print("\nROC AUC: N/A (error)", e)

print("\nTop false negatives (real but predicted fake with high prob):")
fn = merged[(merged['label_bin']==0) & (preds==1)].sort_values('mean_prob', ascending=False).head(10)
print(fn.to_string())

print("\nTop false positives (fake but predicted real with low prob):")
fp = merged[(merged['label_bin']==1) & (preds==0)].sort_values('mean_prob', ascending=True).head(10)
print(fp.to_string())

print("\nWrote aggregated max CSV to:", agg_out)
