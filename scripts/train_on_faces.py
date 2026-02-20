# train_on_faces.py
# Trains a MobileNetV2 on face crops and outputs per-video mean probabilities.
# Usage:
# python scripts\train_on_faces.py --faces_root "data/frames" --out "outputs_faces" --epochs 3 --subset_videos 400 --batch_size 16

import os, argparse, torch
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision import models
import torch.nn as nn
import csv
import numpy as np

class FacesImageFolder(Dataset):
    def __init__(self, root, transform=None, subset_videos=None):
        self.samples = []  # list of (img_path, label, video_id)
        root = Path(root)
        label_dirs = [d for d in root.iterdir() if d.is_dir()]
        vids = []
        for lbl_dir in label_dirs:
            label_name = lbl_dir.name.lower()
            lab = 1 if any(x in label_name for x in ('fake','manip','manipulated','1','true')) else 0
            for vid_dir in sorted([p for p in lbl_dir.iterdir() if p.is_dir()]):
                vids.append((vid_dir, lab))
        if subset_videos:
            vids = vids[:int(subset_videos)]
        for vid_dir, lab in vids:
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
    import pandas as pd
    df = pd.DataFrame(preds_list, columns=['video_id','prob'])
    grouped = df.groupby('video_id').mean().reset_index().rename(columns={'prob':'mean_prob'})
    grouped.to_csv(out_csv, index=False)
    print("Saved video-level preds to", out_csv)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--faces_root', required=True)
    parser.add_argument('--out', default='outputs_faces')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--subset_videos', type=int, default=400)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Device:", device)

    transform = T.Compose([T.Resize((224,224)), T.ToTensor(),
                           T.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))])

    ds = FacesImageFolder(args.faces_root, transform=transform, subset_videos=args.subset_videos)
    if len(ds)==0:
        print("No face images found under", args.faces_root); return
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2)

    model = models.mobilenet_v2(pretrained=True)
    model.classifier[1] = nn.Linear(model.last_channel, 2)
    model = model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    lossfn = nn.CrossEntropyLoss()

    os.makedirs(args.out, exist_ok=True)
    all_preds = []

    for ep in range(args.epochs):
        model.train()
        total_loss = 0.0; correct=0; total=0
        for xb, yb, vids in dl:
            xb = xb.to(device); yb = yb.to(device)
            logits = model(xb)
            loss = lossfn(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds==yb).sum().item()
            total += yb.size(0)
        print(f"Epoch {ep+1}/{args.epochs} loss={total_loss/len(dl):.4f} acc={correct/total:.3f}")

    # Save model
    torch.save(model.state_dict(), os.path.join(args.out, 'model_on_faces.pth'))
    print("Saved model to", os.path.join(args.out, 'model_on_faces.pth'))

    # Inference pass: compute prob per image then aggregate to video
    model.eval()
    transform_eval = transform
    with torch.no_grad():
        for p,lab,vid in ds.samples:
            img = Image.open(p).convert('RGB')
            x = transform_eval(img).unsqueeze(0).to(device)
            logits = model(x)
            prob = torch.softmax(logits, dim=-1)[0,1].item()
            all_preds.append((vid, prob))

    video_preds_csv = os.path.join(args.out, 'video_level_preds.csv')
    video_level_aggregate(all_preds, video_preds_csv)

if __name__ == "__main__":
    main()
