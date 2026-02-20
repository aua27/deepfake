#!/usr/bin/env python3
import argparse, json, pandas as pd, numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix

def find_col(cands, cols):
    for c in cands:
        if c in cols:
            return c
    return None

def try_normalize_label(series):
    return series.astype(str).apply(
        lambda x: 1 if str(x).lower() in ('1','true','fake','manipulated','manip')
        else (0 if str(x).lower() in ('0','false','real','original','not_manip') else None)
    )

parser = argparse.ArgumentParser()
parser.add_argument('--preds', required=True)
parser.add_argument('--manifest', required=True)
parser.add_argument('--out', required=True)
args = parser.parse_args()

preds = pd.read_csv(args.preds)
manifest = pd.read_csv(args.manifest)

video_col_preds = find_col(['video_id','videoid','video','vid','filename','file'], preds.columns)
video_col_manifest = find_col(['video_id','videoid','video','vid','filename','file'], manifest.columns)
if video_col_preds is None:
    possible = [c for c in preds.columns if preds[c].astype(str).str.contains(r'\.mp4', regex=True).any()]
    if possible: video_col_preds = possible[0]
if video_col_manifest is None:
    raise SystemExit("Couldn't detect video id column in manifest (expected video_id or similar).")

if video_col_preds:
    preds = preds.rename(columns={video_col_preds: 'video_id'})
manifest = manifest.rename(columns={video_col_manifest: 'video_id'})

preds['video_id'] = preds['video_id'].astype(str).apply(lambda p: p.split('/')[-1].split('\\')[-1].split('.')[0])
manifest['video_id'] = manifest['video_id'].astype(str).apply(lambda p: p.split('/')[-1].split('\\')[-1].split('.')[0])

merged = pd.merge(preds, manifest[['video_id','label']], on='video_id', how='left')
if 'label' in merged.columns:
    merged['label_num'] = try_normalize_label(merged['label'])
else:
    merged['label_num'] = None

prob_col = find_col(['prob_fake','prob_manipulated','prob','score','mean_prob','pred_prob'], merged.columns)
if not prob_col and 'prob_fake' in merged.columns and 'prob_real' in merged.columns:
    merged['prob_fake_agg'] = pd.to_numeric(merged['prob_fake'], errors='coerce')
    prob_col = 'prob_fake_agg'
if not prob_col:
    numeric_cols = [c for c in merged.columns if pd.api.types.is_numeric_dtype(merged[c])]
    for c in numeric_cols:
        vals = merged[c].dropna()
        if not vals.empty and (vals.between(0,1).all()):
            prob_col = c
            break

pred_col = find_col(['predicted_label','pred','prediction','pred_label'], merged.columns)
if pred_col:
    mapped = merged[pred_col].astype(str).map(
        lambda x: 'fake' if str(x).lower().startswith('fake') or x.strip()=='1'
        else ('real' if str(x).lower().startswith('real') or x.strip()=='0' else x)
    )
    merged['pred_num'] = try_normalize_label(mapped)
else:
    merged['pred_num'] = None

if prob_col and merged['pred_num'].isnull().all():
    merged['pred_num'] = merged[prob_col].apply(lambda x: 1 if pd.notnull(x) and float(x)>=0.5 else (0 if pd.notnull(x) else None))

merged.to_csv(args.out, index=False)
print('Wrote merged CSV to', args.out)
out_json = args.out.replace('.csv','_metrics.json')

valid = merged.dropna(subset=['label_num','pred_num'])
metrics = {}
if len(valid)>0:
    y_true = valid['label_num'].astype(int)
    y_pred = valid['pred_num'].astype(int)
    metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
    metrics['precision'] = float(precision_score(y_true, y_pred))
    metrics['recall'] = float(recall_score(y_true, y_pred))
    metrics['f1'] = float(f1_score(y_true, y_pred))
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
    if prob_col:
        try:
            metrics['roc_auc'] = float(roc_auc_score(valid['label_num'].astype(int), valid[prob_col].astype(float)))
        except Exception:
            metrics['roc_auc'] = None
else:
    metrics['note'] = 'No rows with both label and prediction available for metric computation'
metrics['n_merged_rows'] = int(len(merged))

with open(out_json,'w',encoding='utf8') as f:
    json.dump(metrics, f, indent=2)
print('Wrote metrics to', out_json)
print(json.dumps(metrics, indent=2))
