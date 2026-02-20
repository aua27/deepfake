# demo_infer_video.py
# Usage:
#   python demo_infer_video.py --video "C:\Projects\deepfake\vids\somevideo.mp4" --prototypes "C:\Projects\deepfake\outputs\prototypes.npz"
import os, argparse, numpy as np, torch, cv2
from pathlib import Path
from PIL import Image
from facenet_pytorch import MTCNN
from transformers import AutoImageProcessor, ViTModel

def sample_frame_indices(frame_count, k):
    if frame_count <= k:
        return list(range(frame_count))
    step = frame_count / k
    return [int(i*step) for i in range(k)]

def load_and_crop(frame, mtcnn):
    import numpy as np
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    try:
        crop = mtcnn(img)
        if crop is None: return None
        if hasattr(crop, 'permute'):
            np_img = (crop.permute(1,2,0).int().numpy()).astype('uint8')
        else:
            np_img = crop
        return Image.fromarray(np_img)
    except Exception as e:
        return None

def embed_images(model, processor, images, device):
    inputs = processor(images=images, return_tensors="pt")
    pixel_values = inputs['pixel_values'].to(device)
    with torch.no_grad():
        out = model(pixel_values)
    embeddings = out.last_hidden_state[:,0,:]
    return embeddings.cpu().numpy()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--video', required=True)
    p.add_argument('--prototypes', required=True)
    p.add_argument('--samples', type=int, default=12)
    args = p.parse_args()

    proto = np.load(args.prototypes)
    prot_real = proto['real']
    prot_fake = proto['fake']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    mtcnn = MTCNN(keep_all=False, device=device)
    processor = AutoImageProcessor.from_pretrained('google/vit-base-patch16-224')
    model = ViTModel.from_pretrained('google/vit-base-patch16-224').to(device).eval()

    cap = cv2.VideoCapture(args.video)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    indices = sample_frame_indices(frame_count, args.samples)
    crops = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok: continue
        crop = load_and_crop(frame, mtcnn)
        if crop is not None:
            crops.append(crop)
    cap.release()
    if len(crops)==0:
        print("No faces found in sample frames.")
        return
    emb = embed_images(model, processor, crops, device).mean(axis=0)  # average embedding
    def cos(a,b):
        return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-8))
    score_real = cos(emb, prot_real) if prot_real is not None else -1
    score_fake = cos(emb, prot_fake) if prot_fake is not None else -1

    pred = 'real' if score_real > score_fake else 'fake'
    print("scores — real: {:.4f}, fake: {:.4f} → prediction: {}".format(score_real, score_fake, pred))
    # Print per-frame crop save for demo
    out_demo = Path("C:/Projects/deepfake/outputs/demo_frames")
    os.makedirs(out_demo, exist_ok=True)
    for i, c in enumerate(crops[:8]):
        c.save(out_demo / f"frame_{i:02d}.jpg")
    print("saved example cropped frames to", out_demo)

if __name__ == '__main__':
    main()
