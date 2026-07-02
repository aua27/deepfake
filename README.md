# Multi-Modal Deepfake Detection

Detects manipulated and AI-generated video by combining evidence from **three independent modalities** — the visual frames, the audio track, and the spoken transcript — fused by a meta-classifier into a single verdict.

```bash
python detect.py --input suspect_video.mp4 --output report.json
```

```json
{
    "video_score": 0.345,
    "audio_score": 0.999,
    "text_score": 0.010,
    "fused_verdict": "fake",
    "confidence": 0.998
}
```

This is real output for a FaceForensics++ fake: the frame model is unsure, the audio model is certain, and the fusion layer resolves the disagreement into a confident correct verdict. That cross-modal redundancy is the point — a fake only has to slip past one detector to fool a single-modality system, but it has to fool all three here.

## How it works

```
                        Input video (.mp4)
                              │
        ┌─────────────────────┼──────────────────────┐
        │                     │                      │
   frames (×5)          audio track (ffmpeg)    audio track
        │                     │                      │
        ▼                     ▼                      ▼
 ┌─────────────┐      ┌──────────────┐      ┌──────────────────┐
 │ SigLIP ViT  │      │ WavLM-base+  │      │ Whisper-tiny STT │
 │ fine-tuned  │      │ embeddings   │      │       ↓          │
 │ (fake/real) │      │   ↓ MLP      │      │ DistilBERT +     │
 │             │      │  classifier  │      │ trained head     │
 └──────┬──────┘      └──────┬───────┘      └────────┬─────────┘
        │ p_video            │ p_audio              │ p_text
        └─────────────────────┼──────────────────────┘
                              ▼
              HistGradientBoosting meta-classifier
                              │
                              ▼
                  verdict: fake / real + confidence
```

- **Video** — five frames are sampled, faces are cropped with MTCNN, and a SigLIP ViT fine-tuned on FaceForensics++ scores each crop.
- **Audio** — WavLM embeddings feed a small MLP trained to separate genuine speech from synthetic (TTS/vocoder) audio.
- **Text** — Whisper transcribes the speech and a DistilBERT head scores the claim content of the transcript.
- **Fusion** — a gradient-boosting meta-classifier combines the three probabilities. It is NaN-tolerant: if a modality can't run (no audio track, no detectable face), fusion still produces a verdict from whatever remains.

## Results

| Modality | Model | Dataset | AUC | Accuracy |
|---|---|---|---|---|
| Video | SigLIP ViT (full fine-tune) | FaceForensics++ (c23) | 0.861 / frame, **0.939** / video | 0.752 |
| Audio | WavLM-base-plus + MLP | WaveFake + JSUT | 0.999 | 0.992 |
| Text | DistilBERT + linear head | FibVID claims | 0.909 | 0.969 |
| Fusion | HistGradientBoosting | simulated joint data (19,702 rows) | 0.998 | 0.978 |

Video validation is grouped by video id — frames from the same video never appear in both train and validation, so the score is free of frame-leakage inflation. The per-video AUC aggregates a 5-frame mean, which is exactly what `detect.py` computes at inference. All metrics are persisted in [`metrics/`](metrics/).

## Installation

Requires **Python 3.11+** and **ffmpeg** on PATH.

```bash
git clone https://github.com/aua27/Multi-Model_Deepfake_Detection.git
cd Multi-Model_Deepfake_Detection
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python download_weights.py      # fetches trained weights (~360 MB) from Hugging Face
```

Backbones (WavLM, Whisper-tiny, DistilBERT) download automatically from Hugging Face on first run.

## Usage

```bash
python detect.py --input path/to/video.mp4 --output report.json
```

| Flag | Meaning |
|---|---|
| `--input / -i` | video file to analyze (required) |
| `--output / -o` | JSON report path (default `report.json`) |
| `--config / -c` | config file (default `config.yaml`: device, model paths, fusion threshold) |

CUDA is used automatically when available; CPU-only inference works but takes ~1–2 min per video.

## Retraining

Trained heads ship via `download_weights.py`; datasets are **not** redistributed (FaceForensics++ requires a signed EULA; WaveFake and JSUT are public downloads).

| Stage | Script |
|---|---|
| Video ViT fine-tune | `scripts/colab_train_vit.py` (Colab GPU) |
| Audio MLP | `scripts/train_audio_clf_from_cache.py` |
| Text head | `scripts/train_multiclass.py` |
| Fusion | `scripts/train_fusion.py` on `scripts/generate_fusion_training_data.py` output |

## Known limitations

- **Audio domain confound** — the audio data pairs real Japanese speech (JSUT) with mostly English TTS fakes (WaveFake), so part of the near-perfect audio AUC likely reflects language/domain cues rather than pure synthesis artifacts. Treat the audio score as strongest on TTS-style fakes.
- **Fusion is trained on simulated joint data** — no dataset here contains all three modalities for the same clips, so fusion is trained on per-modality probabilities paired under an independence assumption with realistic missing-modality rates. Its 0.998 AUC is optimistic for correlated real-world manipulations.
- **Video scores are conservatively calibrated** — the frame model ranks real vs fake well (AUC 0.86 frame / 0.94 video) but some fakes score below 0.5 on video alone; fusion typically recovers these through the other modalities.
- **Text is an indirect signal** — it classifies the claim content of the transcript (trained on fact-checked claims), not whether the voice is synthetic.

## License

MIT (code). Model weights and datasets retain their original licenses/terms (FaceForensics++ EULA, WaveFake CC BY-SA, JSUT research terms).
