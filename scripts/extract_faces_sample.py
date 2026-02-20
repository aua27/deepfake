# extract_faces_sample.py (robust: uses MTCNN, falls back to center-crop)
# Usage:
#   python extract_faces_sample.py --src_root "C:\\Projects\\deepfake\\vids" --out_root "C:\\Projects\\deepfake\\data\\frames" --samples 16
import os, argparse
import cv2
from facenet_pytorch import MTCNN
from pathlib import Path
from PIL import Image
import numpy as np

def sample_frame_indices(frame_count, k):
    if frame_count <= k:
        return list(range(frame_count))
    step = frame_count / k
    return [int(i*step) for i in range(k)]

def ensure(p):
    os.makedirs(p, exist_ok=True)

def center_crop_pil_from_frame(frame, size=224):
    h,w = frame.shape[:2]
    side = min(h,w)
    cy, cx = h//2, w//2
    y0 = max(0, cy-side//2); x0 = max(0, cx-side//2)
    crop = frame[y0:y0+side, x0:x0+side]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(cv2.resize(rgb, (size,size)))
    return pil

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src_root', required=True)
    p.add_argument('--out_root', required=True)
    p.add_argument('--samples', type=int, default=16)
    args = p.parse_args()

    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Using device for MTCNN:", device)
    mtcnn = MTCNN(keep_all=False, device=device)

    src_root = Path(args.src_root)
    out_root = Path(args.out_root)
    ensure(out_root)

    for label_dir in ['original_sequences', 'manipulated_sequences']:
        search_root = src_root / label_dir
        if not search_root.exists():
            print(f"skip missing {search_root}")
            continue
        for root, _, files in os.walk(search_root):
            for f in files:
                if not f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    continue
                vid_path = os.path.join(root, f)
                rel = os.path.relpath(root, search_root)
                video_id = Path(rel).as_posix().replace('/', '_') + "_" + Path(f).stem
                out_dir = out_root / ('real' if label_dir.startswith('original') else 'fake') / video_id
                ensure(out_dir)
                if len(list(out_dir.glob('*.jpg'))) >= args.samples:
                    print(f"skipping {video_id} (already done)")
                    continue
                cap = cv2.VideoCapture(vid_path)
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if frame_count == 0:
                    print("empty video:", vid_path); cap.release(); continue
                indices = sample_frame_indices(frame_count, args.samples)
                saved = 0
                for idx in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    # try MTCNN first
                    try:
                        crop = mtcnn(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        if crop is None:
                            # fallback center-crop
                            pil = center_crop_pil_from_frame(frame)
                        else:
                            # crop may be torch tensor or PIL
                            if hasattr(crop, 'permute'):
                                np_img = (crop.permute(1,2,0).int().numpy()).astype('uint8')
                                pil = Image.fromarray(np_img)
                            else:
                                pil = crop
                    except Exception as e:
                        # on any failure fallback to center-crop
                        print("mtcnn error, using center-crop:", e)
                        pil = center_crop_pil_from_frame(frame)
                    out_file = out_dir / f"{saved:03d}.jpg"
                    try:
                        pil.save(out_file)
                        saved += 1
                        if saved >= args.samples:
                            break
                    except Exception as e:
                        print("save fail", e)
                cap.release()
                print(f"processed {video_id}, saved {saved} faces (path: {out_dir})")
if __name__ == '__main__':
    main()
