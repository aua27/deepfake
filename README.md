# Deepfake Detection — Multi-Modal

A multi-modal deepfake detection system that analyzes **video**, **audio**, and **text** to identify manipulated or AI-generated content.

> 🚧 **Work in Progress** — Individual detection pipelines are functional; multi-modal fusion is not yet implemented.

## Architecture

```
┌─────────────────────────────────────────────────┐
│                  Input Media                     │
│         (Video / Audio / Text)                   │
└───────┬──────────┬──────────────┬───────────────┘
        │          │              │
   ┌────▼────┐ ┌───▼───┐  ┌─────▼─────┐
   │  Video  │ │ Audio │  │   Text    │
   │Pipeline │ │Pipeline│  │ Pipeline  │
   └────┬────┘ └───┬───┘  └─────┬─────┘
        │          │              │
        ▼          ▼              ▼
   MobileNetV2  WavLM +      DistilBERT
   / ViT /      MLP Clf      Fine-tuned
   HSV KNN
        │          │              │
        └──────────┴──────────────┘
                   │
            Scores & Verdicts
```

## Detection Pipelines

### 🎥 Video Detection
- **Face extraction** via MTCNN → classification with **MobileNetV2** or **ViT**
- **Histogram baseline**: HSV color histogram KNN approach for quick screening
- Uses [prithivMLmods/deepfake-detector-model-v1](https://huggingface.co/prithivMLmods/deepfake-detector-model-v1) for the demo

### 🔊 Audio Detection
- **WavLM** (Microsoft) embeddings → **MLP classifier**
- Detects synthetic speech from WaveGlow, HiFiGAN, ParallelWaveGAN, MelGAN, and more
- Supports per-segment scoring of video audio tracks

### 📝 Text Detection
- **DistilBERT** fine-tuned on fact-checked claims
- Binary and multiclass variants
- Uses [FibVID](https://github.com/) COVID-19 fake news dataset

## Project Structure

```
├── scripts/                  # All training, inference, and preprocessing scripts
│   ├── preprocess_videos.py  # Extract frames & faces from videos
│   ├── train_on_faces.py     # Train MobileNetV2 on face crops
│   ├── vit_inference.py      # ViT-based frame-level inference
│   ├── run_video_demo.py     # End-to-end video demo with HTML report
│   ├── cache_wavlm_embeddings.py  # Extract & cache WavLM audio embeddings
│   ├── train_audio_clf_from_cache.py  # Train MLP on audio embeddings
│   ├── score_video.py        # Score a video's audio track for deepfakes
│   ├── train_text.py         # Fine-tune DistilBERT for text classification
│   └── ...                   # (34 scripts total)
├── audio_scripts/            # Audio environment setup
├── detect_new_video_hist.py  # Standalone histogram-based video detector
├── run_demo.ps1              # PowerShell demo launcher
├── graphs/FibVID-main/       # FibVID fake news dataset (reference)
├── test/                     # Sample test videos (fake.mp4, real.mp4)
├── demo_input/               # Demo input video
├── requirements_text.txt     # Text pipeline dependencies
├── requirements_video.txt    # Video pipeline dependencies
├── requirements_audio.txt    # Audio pipeline dependencies
└── .gitignore
```

## Setup

### Prerequisites
- Python 3.8+
- ffmpeg (for audio extraction from videos)

### Video Pipeline
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements_video.txt
```

### Audio Pipeline
```bash
# Automated setup script:
.\audio_scripts\setup_audio_env.ps1

# Or manual:
python -m venv .venv_audio
.venv_audio\Scripts\activate
pip install -r requirements_audio.txt
```

### Text Pipeline
```bash
python -m venv venv_text
venv_text\Scripts\activate
pip install -r requirements_text.txt
```

## Quick Start

### Video Demo
```bash
# Run the video demo on a sample video
python scripts/run_video_demo.py --video test/fake.mp4 --name demo --frames 12
# Output: outputs/video_report.html
```

### Audio Scoring
```bash
# Score a video's audio track
python scripts/score_video.py --video test/fake.mp4 --ckpt outputs/clf_ep6_torchscript.pt
```

### Histogram-based Detection
```powershell
.\run_demo.ps1
# or
python detect_new_video_hist.py test\fake.mp4
```

## Data

Training data (frames, audio files, embeddings) and model weights are not included in this repository due to size constraints. To reproduce:

1. **Video data**: Place videos in `data/` following the manifest format, then run `python scripts/preprocess_videos.py`
2. **Audio data**: Place real and generated audio files under `audio/`, create a labels CSV, then run `python scripts/cache_wavlm_embeddings.py`
3. **Text data**: Place train/val/test CSVs in `data/text/`, then run `python scripts/train_text.py`

## Status

- [x] Video preprocessing & face extraction
- [x] Video classification (MobileNetV2, ViT)
- [x] Audio embedding extraction (WavLM)
- [x] Audio classifier training & scoring
- [x] Text classification (DistilBERT)
- [x] Video demo with HTML reports
- [ ] Multi-modal fusion layer
- [ ] Unified API / web interface
- [ ] Comprehensive benchmarking
- [ ] Docker / deployment packaging

## License

TBD
