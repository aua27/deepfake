# scripts/score_from_model.py
import argparse, os, numpy as np, torch
from glob import glob
from tqdm import tqdm
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 2)
        )
    def forward(self, x): return self.net(x)

parser = argparse.ArgumentParser()
parser.add_argument("--emb_dir", required=True)
parser.add_argument("--ckpt", required=True)
parser.add_argument("--out_csv", default="scores.csv")
args = parser.parse_args()

files = sorted(glob(os.path.join(args.emb_dir, "*.npz")))
assert files, f"No .npz files in {args.emb_dir}"
in_dim = np.load(files[0])["emb"].shape[0]

model = MLP(in_dim)
model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
model.eval()

out_lines = []
for p in tqdm(files):
    d = np.load(p)
    emb = torch.tensor(d["emb"].astype("float32")).unsqueeze(0)
    with torch.no_grad():
        score = torch.softmax(model(emb), dim=1)[0, 1].item()
    label = int(d["label"].item())
    src = str(d["src"].tolist()) if "src" in d else p
    out_lines.append(f"{src},{score:.6f},{label}")

with open(args.out_csv, "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines))
print("Scores saved to", args.out_csv)
