# scripts/score_video.py
"""
Usage (example):
.\.venv_audio\Scripts\Activate.ps1
python .\scripts\score_video.py --video "C:\path\to\video.mp4" --ckpt ..\outputs\clf_ep6_torchscript.pt \
    --out_csv video_scores.csv --chunk_sec 4 --threshold 0.5 --agg mean
"""

import argparse, os, subprocess, tempfile, sys
import numpy as np
import soundfile as sf
import librosa
import torch
from transformers import Wav2Vec2FeatureExtractor, WavLMModel
from tqdm import tqdm
import csv

def extract_audio_ffmpeg(video_path, out_wav):
    # requires ffmpeg on PATH
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-ac", "1", "-ar", "16000", "-vn", # mono, 16k, no-video
        out_wav
    ]
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def load_audio_mono_16k(wav_path, sr=16000):
    wav, orig_sr = sf.read(wav_path)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if orig_sr != sr:
        wav = librosa.resample(wav.astype("float32"), orig_sr, sr)
    return wav.astype("float32"), sr

def chunks_from_array(wav, sr, chunk_sec):
    chunk_samples = int(chunk_sec * sr)
    chunks = []
    for start in range(0, len(wav), chunk_samples):
        segment = wav[start:start+chunk_samples]
        if len(segment) < chunk_samples:
            # pad last segment
            pad = chunk_samples - len(segment)
            segment = np.pad(segment, (0,pad))
        chunks.append(segment)
    return chunks

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--ckpt", default=os.path.join("..","outputs","clf_ep6_torchscript.pt"))
    p.add_argument("--wavlm_model", default="microsoft/wavlm-base-plus")
    p.add_argument("--chunk_sec", type=float, default=4.0)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--agg", choices=["mean","max","median"], default="mean")
    p.add_argument("--out_csv", default="video_segment_scores.csv")
    args = p.parse_args()

    # check ffmpeg
    try:
        subprocess.check_call(["ffmpeg","-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        print("ffmpeg not found on PATH. Install ffmpeg first and retry.", file=sys.stderr)
        sys.exit(1)

    # temp wav
    tmpdir = tempfile.mkdtemp(prefix="scorevideo_")
    tmpwav = os.path.join(tmpdir, "extracted_audio.wav")
    print("Extracting audio to:", tmpwav)
    extract_audio_ffmpeg(args.video, tmpwav)

    print("Loading audio and resampling to 16k mono...")
    wav, sr = load_audio_mono_16k(tmpwav, sr=16000)
    duration_sec = len(wav) / sr
    print(f"Audio duration: {duration_sec:.2f} s")

    chunks = chunks_from_array(wav, sr, args.chunk_sec)
    print(f"Number of segments ({args.chunk_sec}s):", len(chunks))

    # load WavLM extractor + model (feature extractor returns list-of-floats -> pytorch)
    print("Loading WavLM feature extractor and model (may download weights)...")
    feat = Wav2Vec2FeatureExtractor.from_pretrained(args.wavlm_model)
    wavlm = WavLMModel.from_pretrained(args.wavlm_model)
    wavlm.eval()

    # load classifier TorchScript
    print("Loading classifier TorchScript:", args.ckpt)
    cls = torch.jit.load(args.ckpt, map_location="cpu")
    cls.eval()

    device = "cpu"
    cls.to(device)

    segment_scores = []
    rows = []
    for i, seg in enumerate(tqdm(chunks, desc="segments")):
        # extractor expects python list
        inputs = feat(seg.tolist(), sampling_rate=sr, return_tensors="pt", padding=True)
        with torch.no_grad():
            out = wavlm(inputs["input_values"]).last_hidden_state  # (1, T, D)
            emb = out.mean(dim=1)  # (1, D)
            # pass to classifier (TorchScript expects tensor input)
            logits = cls(emb)
            probs = torch.softmax(logits, dim=1)[0,1].item()  # fake prob
        segment_scores.append(probs)
        rows.append((i, float(probs)))

    # aggregate
    arr = np.array(segment_scores)
    if args.agg == "mean":
        agg_score = float(arr.mean()) if len(arr)>0 else 0.0
    elif args.agg == "max":
        agg_score = float(arr.max()) if len(arr)>0 else 0.0
    else:
        agg_score = float(np.median(arr)) if len(arr)>0 else 0.0

    # write per-segment CSV
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["segment_index","fake_prob"])
        for i, s in rows:
            w.writerow([i, s])
    print("Per-segment scores written to", args.out_csv)
    print(f"Aggregated ({args.agg}) fake probability: {agg_score:.6f}")
    print(f"Segments above threshold {args.threshold}: {(arr >= args.threshold).sum()} / {len(arr)}")

    verdict = "FAKE_AUDIO" if agg_score >= args.threshold else "LIKELY_REAL_AUDIO"
    print("Verdict:", verdict)

    print("Done. Temporary files are in:", tmpdir)

if __name__ == "__main__":
    main()
