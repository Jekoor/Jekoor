import os, subprocess, sys

stage = "smoke"
try:
    with open("stage.txt", encoding="utf-8") as f:
        stage = f.read().strip() or "smoke"
except FileNotFoundError:
    pass

resume = True
try:
    with open("resume.txt", encoding="utf-8") as f:
        resume = f.read().strip().lower() not in ("false", "0", "no")
except FileNotFoundError:
    pass

cmd = [sys.executable, "scripts/run_kaggle.py", "--stage", stage]
if not resume:
    cmd.append("--no-resume")
try:
    with open("extra_args.txt", encoding="utf-8") as f:
        extra = f.read().strip()
    if extra:
        import shlex
        cmd += shlex.split(extra)
except FileNotFoundError:
    pass
print("running:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
