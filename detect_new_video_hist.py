# detect_new_video_hist.py (fixed calcHist mask argument)
import sys
from pathlib import Path
import numpy as np
import json
import cv2
from sklearn.neighbors import NearestNeighbors
import math
import pandas as pd

ROOT = Path(__file__).resolve().parent
VIDS = ROOT / "vids"
OUT = ROOT / "visual_out"
OUT.mkdir(parents=True, exist_ok=True)

# config
N_FRAMES = 8
H_BINS = 16
S_BINS = 16
K = 11
SUSPICION_THRESHOLD = 0.5  # if proportion of manipulated neighbors >= threshold -> suspicious

def video_hist_descriptor(vpath, n_frames=N_FRAMES):
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        return None
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if length == 0:
        cap.release()
        return None
    frames_idx = np.linspace(0, max(0,length-1), num=n_frames, dtype=int)
    feats = []
    for idx in frames_idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [H_BINS, S_BINS], [0, 180, 0, 256])
        h = h.flatten()
        if h.sum() > 0:
            h = h / h.sum()
        feats.append(h)
    cap.release()
    if not feats:
        return None
    desc = np.mean(feats, axis=0)
    if desc.sum() > 0:
        desc = desc / desc.sum()
    return desc.astype(np.float32)

def load_dataset():
    desc_file = OUT / "dataset_hist_desc.npy"
    meta_file = OUT / "dataset_hist_meta.json"
    if not desc_file.exists() or not meta_file.exists():
        print("Dataset descriptors missing. Please run visual_out_precompute.py first.")
        return None, None
    descs = np.load(desc_file)
    metas = json.load(open(meta_file,"r",encoding="utf-8"))
    return descs, metas

def load_labels_map():
    labels_file = VIDS / "labels.csv"
    if labels_file.exists():
        try:
            df = pd.read_csv(labels_file)
            return dict(zip(df['relative_path'], df['manipulation']))
        except Exception:
            return {}
    return {}

def detect(new_video_path):
    descs, metas = load_dataset()
    if descs is None:
        return {"error":"no dataset descriptors"}
    q = video_hist_descriptor(new_video_path)
    if q is None:
        return {"error":"could not read new video or extract frames"}
    nn = NearestNeighbors(n_neighbors=min(K, len(descs)), metric='euclidean').fit(descs)
    dists, idxs = nn.kneighbors([q])
    idxs = idxs[0].tolist()
    neighbors = [metas[i] for i in idxs]
    labels_map = load_labels_map()
    votes = []
    for n in neighbors:
        lab = labels_map.get(n, "unknown")
        # treat unknown conservatively as manipulated (1) OR you can treat as neutral (0.5)
        vote = 1 if lab != "original" else 0
        votes.append(vote)
    score = float(sum(votes)/len(votes))
    suspicious = score >= SUSPICION_THRESHOLD
    return {"neighbors": neighbors, "score": score, "suspicious": bool(suspicious), "distances": dists[0].tolist()}

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python detect_new_video_hist.py <path-to-new-video.mp4>")
        sys.exit(1)
    newp = Path(sys.argv[1])
    if not newp.exists():
        print("File not found:", newp)
        sys.exit(1)
    res = detect(newp)
    print(json.dumps(res, indent=2))
