#!/usr/bin/env python3
"""
train_balanced.py
Train MobileNetV2 with balanced sampling across real/fake videos.
"""

import os, torch, random, argparse
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
import pandas as pd
import numpy as np

class FacesDataset(torch.utils.data.Dataset):
    def __init__(self, faces_root, transform=None):
        self.samples = []
        for label_dir in Path(faces_root).iterdir():
            if not label_dir.is_dir(): continue
            label = 1 if "fake" in label_dir.name.lower() else 0
            for vid_dir in label_dir.iterdir():
                for img in vid_dir.glob("*.jpg"):
                    self.samples.append((str(img), label))
        self.transform = transform
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        p, lab = self.samples[idx]
        img = Image.open(p).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, torch.tensor(lab, dtype=torch.long)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--faces_root', required=True)
    p.add_argument('--out', default='outputs_faces_v4')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch_size', type=int, default=16)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3,0.3,0.3,0.1),
        transforms.ToTensor(),
        transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))
    ])

    ds = FacesDataset(args.faces_root, transform)
    labels = [lab for _, lab in ds.samples]
    class_counts = np.bincount(labels)
    weights = 1. / class_counts
    sample_weights = [weights[lab] for lab in labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    print(f"Dataset size: {len(ds)}, Class counts: {class_counts.tolist()}")

    dl = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    model = models.mobilenet_v2(pretrained=True)
    model.classifier[1] = nn.Linear(model.last_channel, 2)
    model = model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    lossfn = nn.CrossEntropyLoss()

    for ep in range(args.epochs):
        model.train()
        total_loss = 0.0; correct = 0; total = 0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = lossfn(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item()
            pred = logits.argmax(1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
        print(f"Epoch {ep+1}/{args.epochs} loss={total_loss/len(dl):.4f} acc={correct/total:.4f}")

    torch.save(model.state_dict(), os.path.join(args.out, 'model_on_faces_balanced.pth'))
    print("Saved model to", os.path.join(args.out, 'model_on_faces_balanced.pth'))

if __name__ == "__main__":
    main()
