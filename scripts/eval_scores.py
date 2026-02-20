# scripts/eval_scores.py
import sys, numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.interpolate import interp1d

fn = sys.argv[1] if len(sys.argv) > 1 else "scores.csv"
lines = [l.strip() for l in open(fn, "r", encoding="utf-8") if l.strip()]

scores, labels = [], []
for line in lines:
    parts = line.split(",")
    score, label = float(parts[-2]), int(parts[-1])
    scores.append(score); labels.append(label)

scores, labels = np.array(scores), np.array(labels)
auc = roc_auc_score(labels, scores)
print("ROC AUC:", auc)

fpr, tpr, thresholds = roc_curve(labels, scores)
fnr = 1 - tpr
eer_thresh = interp1d(fpr - fnr, thresholds)(0.0)
eer = fpr[(np.abs(thresholds - eer_thresh)).argmin()]
print("Approx EER:", eer)
