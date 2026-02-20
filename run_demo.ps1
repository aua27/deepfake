# run_demo.ps1 -- run precompute then detect on a test video
cd $PSScriptRoot

# 1) precompute descriptors (only if not already computed)
python .\visual_out_precompute.py

# 2) detect a sample new video
# Replace the path below with the actual file you want to test:
$test = "C:\path\to\new_video.mp4"
python .\detect_new_video_hist.py $test
