#!/usr/bin/env python3
"""
infer_per_image_val.py
Run inference on all face crops from data/frames using the balanced MobileNet model.
Outputs per-image probabilities for later aggregation and evaluation.
"""

import torch, os, argparse
from torchvision import models, transforms
from torch.utils.data import DataLoader
from PIL import Image
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import torch.nn.functional as F

class FacesDataset(torch.utils.data.Dataset):
    def __init__(self, faces_root, transform=None):
        self.samples = []
        for label_dir in Path(faces_root).iterdir():
            if not label_dir.is_dir(): continue
            label = 1 if "fake" in label_dir.name.lower() else 0
            for vid_dir in label_dir.iterdir():
                if not vid_dir.is_dir(): continue
                for img in vid_dir.glob("*.jpg"):
                    video_id = vid_dir.name
                    self.samples.append((str(img), video_id, label))
        self.transform = transform
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        p, vid, lab = self.samples[idx]
        img = Image.open(p).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, vid, lab

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--faces_root", default="data/frames")
    p.add_argument("--out", default="outputs_faces_v4/per_image_preds_val_balanced.csv")
    args = p.parse_args()

    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))
    ])

    ds = FacesDataset(args.faces_root, transform)
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    model = models.mobilenet_v2(pretrained=False)
    model.classifier[1] = torch.nn.Linear(model.last_channel, 2)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model = model.to(device)
    model.eval()

    rows = []
    with torch.no_grad():
        for imgs, vids, labs in tqdm(dl, desc="Inferring"):
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = F.softmax(logits, dim=1)[:,1]  # probability of fake
            for v, p, l in zip(vids, probs.cpu().numpy(), labs):
                rows.append({"video_id": v, "prob": float(p), "label": int(l)})

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote per-image predictions to {args.out}")
    print(df.head())

if __name__ == "__main__":
    main()
