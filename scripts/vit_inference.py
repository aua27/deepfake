#!/usr/bin/env python3
"""
vit_inference.py

Run frame/face-level ViT inference and aggregate to video-level predictions.

Assumptions:
 - Input folder structure: <images_root>/<label>/<video_id>/*.jpg
   e.g. data/frames/real/VID123/frame_000010.jpg
         data/frames/fake/VID050/frame_000020.jpg
 - Uses a pretrained `google/vit-base-patch16-224` by default (cpu).
 - Outputs CSV: data/vit_video_predictions.csv

Usage (example):
  python scripts/vit_inference.py --images_root data/frames --out_csv data/vit_video_predictions.csv --batch_size 16 --max_videos 50
"""
import argparse
from pathlib import Path
import torch
from tqdm import tqdm
from PIL import Image
import csv
import math

# transformers imports
from transformers import ViTForImageClassification, ViTImageProcessor

def iter_video_dirs(images_root: Path, max_videos: int = None):
    """
    Yield tuples (label, video_id, list_of_image_paths)
    """
    images_root = images_root.resolve()
    labels = [p for p in sorted(images_root.iterdir()) if p.is_dir()]
    count = 0
    for label_dir in labels:
        label = label_dir.name
        for vid_dir in sorted([d for d in label_dir.iterdir() if d.is_dir()]):
            imgs = sorted([p for p in vid_dir.glob("*.jpg")])
            if not imgs:
                continue
            yield label, vid_dir.name, imgs
            count += 1
            if max_videos and count >= max_videos:
                return

def load_images(image_paths):
    imgs = []
    for p in image_paths:
        try:
            imgs.append(Image.open(p).convert("RGB"))
        except Exception:
            # skip unreadable images
            continue
    return imgs

def batchify(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

def main(args):
    device = torch.device("cpu")
    model_name = args.model_name

    print(f"Loading model {model_name} on {device}")
    processor = ViTImageProcessor.from_pretrained(model_name)
    model = ViTForImageClassification.from_pretrained(model_name).to(device)
    model.eval()

    out_rows = []
    video_iter = iter_video_dirs(Path(args.images_root), max_videos=args.max_videos)
    total_videos = 0
    for label, video_id, img_paths in tqdm(video_iter, desc="videos"):
        total_videos += 1
        # optionally subsample frames per video for speed
        if args.max_frames_per_video and len(img_paths) > args.max_frames_per_video:
            step = math.ceil(len(img_paths) / args.max_frames_per_video)
            img_paths = img_paths[::step]

        # Load PIL images lazily in batches to limit memory
        all_logits = []
        for chunk in batchify(img_paths, args.batch_size):
            images = load_images(chunk)
            if not images:
                continue
            # processor returns pixel values
            inputs = processor(images=images, return_tensors="pt")
            with torch.no_grad():
                inputs = {k: v.to(device) for k, v in inputs.items()}
                outputs = model(**inputs)
                logits = outputs.logits.cpu()  # shape (batch, num_labels)
                all_logits.append(logits)

        if not all_logits:
            # no valid images processed
            out_rows.append({
                "video_id": video_id,
                "label": label,
                "num_images": 0,
                "prob_real": "",
                "prob_fake": "",
                "predicted_label": "no_images"
            })
            continue

        # concat logits and average
        all_logits = torch.cat(all_logits, dim=0)  # (N, C)
        avg_logits = all_logits.mean(dim=0, keepdim=True)  # (1, C)
        probs = torch.softmax(avg_logits, dim=1).squeeze(0).tolist()  # list length C

        # Determine label mapping: assume model has id2label like {'0': 'LABEL_0', '1': 'LABEL_1'}
        id2label = model.config.id2label if hasattr(model.config, "id2label") else None

        # By convention many pretrained ViT classification heads are ImageNet (1000 classes).
        # For our binary use-case (we fine-tune later), we interpret:
        # - If model has 2 classes -> treat index 0 as "real", index 1 as "fake"
        # - Else, attempt to map label names if available, otherwise fallback to argmax.
        num_classes = probs.__len__()
        if num_classes == 2:
            prob_real = float(probs[0])
            prob_fake = float(probs[1])
            pred_idx = int(torch.argmax(avg_logits).item())
            predicted_label = "real" if pred_idx == 0 else "fake"
        else:
            # fallback: take top-1 class and treat as "fake" vs "real" unknown.
            # We'll output the top label name and its probability.
            top_idx = int(torch.argmax(avg_logits).item())
            top_prob = float(probs[top_idx])
            label_name = id2label.get(top_idx, str(top_idx)) if id2label else str(top_idx)
            prob_real, prob_fake = "", ""
            predicted_label = f"top:{label_name}:{top_prob:.4f}"

        out_rows.append({
            "video_id": video_id,
            "label": label,
            "num_images": len(img_paths),
            "prob_real": prob_real,
            "prob_fake": prob_fake,
            "predicted_label": predicted_label
        })

    # Save CSV
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=["video_id", "label", "num_images", "prob_real", "prob_fake", "predicted_label"])
        writer.writeheader()
        for r in out_rows:
            writer.writerow(r)

    print(f"Wrote predictions for {len(out_rows)} videos to {out_csv}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--images_root", type=str, default="data/frames", help="Root folder of images organized by label/video_id")
    p.add_argument("--out_csv", type=str, default="data/vit_video_predictions.csv", help="Output CSV path")
    p.add_argument("--model_name", type=str, default="google/vit-base-patch16-224", help="Huggingface ViT model name")
    p.add_argument("--batch_size", type=int, default=8, help="Batch size for image inference")
    p.add_argument("--max_videos", type=int, default=None, help="Limit number of videos to process (useful for quick tests)")
    p.add_argument("--max_frames_per_video", type=int, default=200, help="Max frames/faces to sample per video for inference")
    args = p.parse_args()
    main(args)
