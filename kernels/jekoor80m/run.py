import subprocess, sys, os
print("cloning repo...", flush=True)
subprocess.run(["git", "clone", "https://github.com/Jekoor/Jekoor.git", "/kaggle/working/Jekoor"], check=True)
os.chdir("/kaggle/working/Jekoor")
print("installing dependencies (torch preinstalled)...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
    "transformers>=4.45", "trl>=0.12", "datatrove>=0.11", "datasets>=2.20",
    "tokenizers>=0.20", "accelerate>=1.0", "datasketch>=1.6", "safetensors>=0.4",
    "zstandard>=0.22", "langdetect>=1.0.9", "huggingface_hub>=0.25", "lm-eval>=0.4"], check=True)
print("running smoke pipeline...", flush=True)
subprocess.run([sys.executable, "scripts/run_kaggle.py", "--smoke"], check=True)
