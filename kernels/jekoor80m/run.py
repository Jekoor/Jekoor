import subprocess, sys, os
print("installing requirements...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
print("cloning repo...", flush=True)
subprocess.run(["git", "clone", "https://github.com/Jekoor/Jekoor.git", "/kaggle/working/Jekoor"], check=True)
os.chdir("/kaggle/working/Jekoor")
print("running smoke pipeline...", flush=True)
subprocess.run([sys.executable, "scripts/run_kaggle.py", "--smoke"], check=True)
