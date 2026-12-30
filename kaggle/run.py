import os
import shlex
import subprocess
import sys

# The Kaggle kernel only uploads run.py, so this file must bootstrap the repo.
# The workflow rewrites these constants before pushing.
STAGE = "smoke"
RESUME = True
EXTRA_ARGS = ""
REPO_URL = "https://github.com/Jekoor/Jekoor.git"
REPO_REF = "main"

WORK = os.environ.get("KAGGLE_WORKING", "/kaggle/working")
REPO_DIR = os.path.join(WORK, "Jekoor")


def run(cmd, cwd=None):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=cwd)


def ensure_repo():
    os.makedirs(WORK, exist_ok=True)
    if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
        run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR])
    else:
        run(["git", "fetch", "--depth", "1", "origin", REPO_REF], cwd=REPO_DIR)
        run(["git", "checkout", "--force", REPO_REF], cwd=REPO_DIR)
    os.chdir(REPO_DIR)


def deps_installed():
    try:
        import accelerate  # noqa: F401
        import datasketch  # noqa: F401
        import datatrove  # noqa: F401
        import datasets  # noqa: F401
        import huggingface_hub  # noqa: F401
        import langdetect  # noqa: F401
        import lm_eval  # noqa: F401
        import pyarrow  # noqa: F401
        import requests  # noqa: F401
        import safetensors  # noqa: F401
        import tokenizers  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import trl  # noqa: F401
        import yaml  # noqa: F401
        import zstandard  # noqa: F401
    except Exception:
        return False
    return True


def install_deps():
    if os.environ.get("KAGGLE_SKIP_INSTALL") == "1":
        print("KAGGLE_SKIP_INSTALL=1: skipping pip install", flush=True)
        return
    if deps_installed():
        print("dependencies already installed; skipping pip install", flush=True)
        return
    run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])


def main():
    ensure_repo()
    input_root = "/kaggle/input"
    if os.path.isdir(input_root):
        print("KAGGLE_INPUTS", sorted(os.listdir(input_root)), flush=True)
    if os.environ.get("KAGGLE_DRY_RUN") == "1":
        cmd = [sys.executable, "scripts/run_kaggle.py", "--stage", STAGE]
        if not RESUME:
            cmd.append("--no-resume")
        cmd += shlex.split(EXTRA_ARGS)
        print("DRY_RUN:", " ".join(cmd), flush=True)
        return
    install_deps()
    cmd = [sys.executable, "scripts/run_kaggle.py", "--stage", STAGE]
    if not RESUME:
        cmd.append("--no-resume")
    cmd += shlex.split(EXTRA_ARGS)
    print("running:", " ".join(cmd), flush=True)
    run(cmd, cwd=REPO_DIR)


if __name__ == "__main__":
    main()