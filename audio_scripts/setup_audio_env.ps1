# Save as C:\Projects\deepfake\setup_audio_env.ps1
# Run in PowerShell (as your user): 
# cd C:\Projects\deepfake
# .\setup_audio_env.ps1

param(
    [string]$ProjectRoot = "$PSScriptRoot\..",
    [string]$VenvName = ".venv_audio",
    [switch]$UseGPU = $false
)

Write-Host "`n== Audio environment setup starting =="

Set-Location $ProjectRoot

# 1) create venv
if (Test-Path "$ProjectRoot\$VenvName") {
    Write-Host "Venv $VenvName already exists at $ProjectRoot\$VenvName"
} else {
    Write-Host "Creating venv: $VenvName"
    python -m venv $VenvName
}

# 2) activate (PowerShell activation command shown for the user)
$activate = ".\$VenvName\Scripts\Activate.ps1"
Write-Host "`nTo use audio venv run: `n`n    $activate`n"

# 3) install packages (CPU-safe by default)
Write-Host "Activating venv and installing packages..."
& "$ProjectRoot\$VenvName\Scripts\Activate.ps1"

python -m pip install --upgrade pip

if ($UseGPU) {
    Write-Host "GPU option selected: you must edit this script to use the exact CUDA wheel matching your system."
    Write-Host "For now continuing with CPU-safe install."
}

Write-Host "Installing PyTorch (CPU) + torchvision + torchaudio (version 2.2.2) ..."
pip install --extra-index-url https://download.pytorch.org/whl/cpu `
    "torch==2.2.2+cpu" "torchvision==0.17.2+cpu" "torchaudio==2.2.2" --no-deps

Write-Host "Installing audio & ML packages: transformers, soundfile, librosa, tqdm, scikit-learn, numpy ..."
pip install transformers soundfile librosa tqdm scikit-learn numpy

# 4) quick verification
Write-Host "`nVerifying torch and library imports..."
python - <<'PY'
import sys
try:
    import torch, transformers, soundfile, librosa, sklearn, numpy
    print("OK: imports succeeded")
    print("torch version:", getattr(torch, "__version__", "unknown"))
    print("cuda available:", torch.cuda.is_available())
except Exception as e:
    print("ERROR importing libs:", e)
    sys.exit(1)
PY

Write-Host "`n== Setup complete. Next steps =="
Write-Host "1) Prepare a small labels CSV (see the sample PowerShell snippets in the README below)."
Write-Host "2) Run (example) -- cache embeddings for a small sample:"
Write-Host "   python .\scripts\cache_wavlm_embeddings.py --labels ..\audio_labels_small.csv --out_dir ..\data\embeddings --max_sec 4"
Write-Host "3) Train classifier:"
Write-Host "   python .\scripts\train_audio_clf_from_cache.py --emb_dir ..\data\embeddings --out_dir ..\outputs --epochs 6 --batch 32"

Write-Host "`nIf you want GPU wheels, run `n  nvidia-smi` and tell me the GPU / CUDA version and I will give the exact pip line to install a CUDA-matched torch wheel."
