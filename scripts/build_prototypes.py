# build_prototypes.py
# Usage:
#   python build_prototypes.py --frames_root "C:\\Projects\\deepfake\\data\\frames" --out "C:\\Projects\\deepfake\\outputs\\prototypes.npz" --videos_per_class 8
import os, argparse
import numpy as np
from pathlib import Path
from PIL import Image
import torch
from tqdm import tqdm
from transformers import AutoImageProcessor, ViTModel

def load_image(path, size=224):
    img = Image.open(path).convert('RGB').resize((size,size))
    return img

def embed_images(model, processor, images, device):
    # images: list of PIL images
    inputs = processor(images=images, return_tensors="pt")
    pixel_values = inputs['pixel_values'].to(device)
    with torch.no_grad():
        out = model(pixel_values)
    # CLS token is at index 0
    embeddings = out.last_hidden_state[:,0,:]  # (N, D)
    return embeddings.cpu().numpy()

def avg_embedding_for_video(video_dir, model, processor, device, max_images=12):
    images = []
    for i, p in enumerate(sorted(Path(video_dir).glob('*.jpg'))):
        if i >= max_images: break
        images.append(load_image(p))
    if len(images)==0:
        return None
    emb = embed_images(model, processor, images, device)  # (n, D)
    return emb.mean(axis=0)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--frames_root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--videos_per_class', type=int, default=8)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("device:", device)
    processor = AutoImageProcessor.from_pretrained('google/vit-base-patch16-224')
    model = ViTModel.from_pretrained('google/vit-base-patch16-224').to(device).eval()

    root = Path(args.frames_root)
    protos = {}
    for cls in ['real','fake']:
        cls_dir = root / cls
        if not cls_dir.exists():
            print("missing", cls_dir); continue
        video_dirs = sorted([d for d in cls_dir.iterdir() if d.is_dir()])[:args.videos_per_class]
        vecs = []
        for vd in tqdm(video_dirs, desc=cls):
            ave = avg_embedding_for_video(vd, model, processor, device, max_images=12)
            if ave is not None:
                vecs.append(ave)
        if len(vecs)==0:
            print("no embeddings for", cls); continue
        protos[cls] = np.stack(vecs).mean(axis=0)
        print(f"{cls} prototype prepared from {len(vecs)} videos")
    np.savez(args.out, real=protos.get('real'), fake=protos.get('fake'))
    print("saved prototypes to", args.out)

if __name__ == '__main__':
    main()
