#!/usr/bin/env python3
# train_and_eval_split.py
"""
Train MobileNet on faces with a video-level stratified train/val split.

Usage:
  python scripts/train_and_eval_split.py --faces_root data/frames --manifest data/video_index.csv --out outputs_faces_v3 --val_frac 0.2 --epochs 3 --batch_size 16 --seed 42

Outputs:
 - model saved to <out>/model_on_faces.pth
 - val video-level preds: <out>/video_level_preds_val.csv
 - merged metrics: <out>/video_level_preds_with_label_metrics.json
"""
import argparse, os, random, csv
import json
from pathlib import Path
import pandas as pd
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

class FacesVideoDataset(Dataset):
    def __init__(self, faces_root, video_ids, transform=None):
        self.samples = []  # (img_path, label, video_id)
        faces_root = Path(faces_root)
        for label_dir in [d for d in faces_root.iterdir() if d.is_dir()]:
            lbl = label_dir.name.lower()
            lab = 1 if any(x in lbl for x in ('fake','manip','manipulated','1','true')) else 0
            for vid_dir in sorted([d for d in label_dir.iterdir() if d.is_dir() and d.name in video_ids]):
                for img in vid_dir.glob('*.jpg'):
                    self.samples.append((str(img), lab, vid_dir.name))
        self.transform = transform
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        p, lab, vid = self.samples[idx]
        img = Image.open(p).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, torch.tensor(lab, dtype=torch.long), vid

def video_level_aggregate(preds_list, out_csv):
    df = pd.DataFrame(preds_list, columns=['video_id','prob'])
    grouped = df.groupby('video_id').mean().reset_index().rename(columns={'prob':'mean_prob'})
    grouped.to_csv(out_csv, index=False)
    print("Saved video-level preds to", out_csv)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--faces_root', required=True)
    p.add_argument('--manifest', default='data/video_index.csv')
    p.add_argument('--out', default='outputs_faces_v3')
    p.add_argument('--val_frac', type=float, default=0.2)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    manifest = pd.read_csv(args.manifest)
    # Keep only videos that have face dirs present
    faces_root = Path(args.faces_root)
    available_videos = []
    for _, row in manifest.iterrows():
        vid = str(row['video_id'])
        label = row['label']
        d = faces_root / label / vid
        if d.exists() and any(d.glob('*.jpg')):
            available_videos.append((vid, label))
    if not available_videos:
        raise SystemExit("No videos with face crops detected under faces_root. Run extraction first.")

    df_av = pd.DataFrame(available_videos, columns=['video_id','label'])
    df_av['label_bin'] = df_av['label'].apply(lambda x: 1 if str(x).lower() in ('fake','manipulated','1','true') else 0)

    # stratified split on label_bin at video level
    train_vids, val_vids = train_test_split(df_av['video_id'], test_size=args.val_frac,
                                             stratify=df_av['label_bin'], random_state=args.seed)
    train_vids = set(train_vids.astype(str).tolist())
    val_vids = set(val_vids.astype(str).tolist())
    print(f"Train videos: {len(train_vids)}, Val videos: {len(val_vids)}")

    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))
    ])
    transform_eval = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))
    ])

    train_ds = FacesVideoDataset(args.faces_root, train_vids, transform=transform)
    val_ds = FacesVideoDataset(args.faces_root, val_vids, transform=transform_eval)
    print("Train images:", len(train_ds), "Val images:", len(val_ds))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Device:", device)

    model = models.mobilenet_v2(pretrained=True)
    model.classifier[1] = nn.Linear(model.last_channel, 2)
    model = model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    lossfn = nn.CrossEntropyLoss()

    # training
    for ep in range(args.epochs):
        model.train()
        total_loss = 0.0; correct=0; total=0
        for xb, yb, vids in train_loader:
            xb = xb.to(device); yb = yb.to(device)
            logits = model(xb)
            loss = lossfn(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds==yb).sum().item()
            total += yb.size(0)
        print(f"Epoch {ep+1}/{args.epochs} loss={total_loss/len(train_loader):.4f} acc={correct/total:.4f}")

    # save model
    torch.save(model.state_dict(), os.path.join(args.out, 'model_on_faces.pth'))
    print("Saved model to", os.path.join(args.out, 'model_on_faces.pth'))

    # val inference (per-image -> aggregate to per-video)
    model.eval()
    preds_list = []
    with torch.no_grad():
        for p, lab, vid in val_ds.samples:
            img = Image.open(p).convert('RGB')
            x = transform_eval(img).unsqueeze(0).to(device)
            logits = model(x)
            prob = torch.softmax(logits, dim=-1)[0,1].item()
            preds_list.append((vid, prob))

    out_csv = os.path.join(args.out, 'video_level_preds_val.csv')
    video_level_aggregate(preds_list, out_csv)

    # merge & compute metrics by calling internal evaluation
    merged = pd.merge(pd.read_csv(out_csv), manifest[['video_id','label']], on='video_id', how='left')
    merged['label_num'] = merged['label'].apply(lambda x: 1 if str(x).lower() in ('fake','manipulated','1','true') else 0)
    # compute metrics
    valid = merged.dropna(subset=['label_num','mean_prob'])
    y_true = valid['label_num'].astype(int).values
    y_prob = valid['mean_prob'].astype(float).values
    y_pred = (y_prob >= 0.5).astype(int)
    metrics = {}
    metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
    metrics['precision'] = float(precision_score(y_true, y_pred))
    metrics['recall'] = float(recall_score(y_true, y_pred))
    metrics['f1'] = float(f1_score(y_true, y_pred))
    try:
        metrics['roc_auc'] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        metrics['roc_auc'] = None
    metrics['n_val_videos'] = int(len(valid))
    out_metrics = os.path.join(args.out, 'video_level_preds_with_label_metrics.json')
    with open(out_metrics, 'w', encoding='utf8') as f:
        json.dump(metrics, f, indent=2)
    print("Wrote metrics to", out_metrics)
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()
