# test_mtcnn_one.py
from facenet_pytorch import MTCNN
import cv2, os
from PIL import Image

video = r"C:\Projects\deepfake\vids\manipulated_sequences\Deepfakes\c23\videos\004_982.mp4"  # change as needed
outdir = r"C:\Projects\deepfake\data\frames\debug_004_982"
os.makedirs(outdir, exist_ok=True)
cap = cv2.VideoCapture(video)
mtcnn = MTCNN(keep_all=True, device='cpu')
i=0; saved=0
while saved < 20:
    ret, frame = cap.read()
    if not ret: break
    if i % 30 == 0:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes, probs = mtcnn.detect(rgb)
        if boxes is not None:
            for idx,b in enumerate(boxes):
                x1,y1,x2,y2 = [int(v) for v in b]
                face = rgb[y1:y2,x1:x2]
                if face.size==0: continue
                Image.fromarray(face).save(os.path.join(outdir, f'face_{i:06d}_{idx}.jpg'))
                saved += 1
    i += 1
cap.release()
print("Saved", saved, "faces to", outdir)
