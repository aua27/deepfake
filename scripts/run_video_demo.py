# run_video_demo.py
# Usage:
#   python run_video_demo.py --video ".\\demo_input\\demo.mp4" --name demo --frames 12
MODEL_NAME = "models/video_model"
import argparse, os, json, subprocess
from pathlib import Path
from PIL import Image
import cv2, numpy as np, torch
from transformers import AutoImageProcessor, AutoModelForImageClassification, logging
logging.set_verbosity_error()

MODEL_NAME = "prithivMLmods/deepfake-detector-model-v1"
ID2LABEL = {"0":"fake", "1":"real"}

def ensure(p): os.makedirs(p, exist_ok=True)

def sample_frames(video_path, num):
    cap = cv2.VideoCapture(str(video_path))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if frame_count == 0:
        cap.release(); return []
    step = max(1, frame_count // num)
    imgs = []
    for i in range(0, frame_count, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok: continue
        imgs.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if len(imgs) >= num: break
    cap.release()
    return imgs

def run_model(images, model, processor, device):
    pil_imgs = [Image.fromarray(img) for img in images]
    inputs = processor(images=pil_imgs, return_tensors="pt")
    pv = inputs['pixel_values'].to(device)
    with torch.no_grad():
        out = model(pv)
    logits = out.logits.cpu().numpy()
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return probs

def aggregate(probs):
    mean = probs.mean(axis=0)
    idx = int(np.argmax(mean))
    return ID2LABEL.get(str(idx), str(idx)), float(mean[idx]), mean.tolist()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--video', required=True)
    p.add_argument('--name', default='demo')
    p.add_argument('--frames', type=int, default=12)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    video = Path(args.video)
    if not video.exists(): raise SystemExit("Video not found: "+str(video))
    root = Path.cwd()
    demo_in = root / "demo_input"; ensure(demo_in)
    demo_video = demo_in / f"{args.name}.mp4"
    # copy for HTML convenience if different
    if video.resolve() != demo_video.resolve():
        import shutil
        shutil.copyfile(str(video), str(demo_video))

    outputs = root / "outputs"; ensure(outputs)
    frames_out = outputs / "video_frames"; ensure(frames_out)

    print("Device:", args.device)
    print("Loading model.")
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModelForImageClassification.from_pretrained(MODEL_NAME).to(args.device).eval()

    print(f"Sampling up to {args.frames} frames from video...")
    imgs = sample_frames(demo_video, args.frames)
    if len(imgs) == 0:
        raise SystemExit("No frames extracted from video.")
    print("Running model on frames...")
    probs = run_model(imgs, model, processor, args.device)

    frames_meta = []
    for i, (img, pvec) in enumerate(zip(imgs, probs)):
        thumb = frames_out / f"frame_{i:02d}.jpg"
        Image.fromarray(img).resize((320,320)).save(thumb)
        pred_idx = int(np.argmax(pvec)); pred_label = ID2LABEL.get(str(pred_idx), str(pred_idx))
        conf = float(pvec[pred_idx])
        frames_meta.append({"thumb": str(thumb).replace('\\','/'), "pred": pred_label, "conf": conf, "probs": pvec.tolist()})

    video_label, video_conf, mean_probs = aggregate(probs)
    video_res = {"label": video_label, "confidence": video_conf, "mean_probs": mean_probs}
    with open(outputs / "video_result.json", "w", encoding="utf8") as f:
        json.dump({"video": video_res, "frames": frames_meta}, f, indent=2)

    # small HTML report
    html = "<html><head><meta charset='utf-8'><title>Video Demo</title></head><body>"
    html += f"<h1>Video: {args.name}</h1><h2>Prediction: {video_label} ({video_conf:.3f})</h2>"
    html += f"<video width='640' controls src='demo_input/{demo_video.name}'></video>"
    html += "<h3>Frames</h3><ul>"
    for fm in frames_meta:
        html += f"<li><img src='{fm['thumb']}' width='160'/> {fm['pred']} {fm['conf']:.3f}</li>"
    html += "</ul></body></html>"
    (outputs / "video_report.html").write_text(html, encoding='utf8')
    print("Done. Report:", str(outputs / "video_report.html"))

if __name__ == '__main__':
    main()
