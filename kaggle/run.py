import os
import shlex
import subprocess
import sys

# The workflow rewrites these constants before pushing (set_kernel_run_config.py).
STAGE = "smoke"
RESUME = True
EXTRA_ARGS = ""
# "" = use the code bundled with the kernel upload (repo can stay private).
# Set a git URL only to clone a public repo instead of using the bundle.
REPO_URL = ""
REPO_REF = "main"
# Bundled script kernels did not upload the extra bundle files in this run, so
# fall back to the public repo when the bundle is incomplete. Keep REPO_URL=""
# for private repos that are uploaded with the bundle; set REPO_URL explicitly
# to clone a private repo with credentials.
PUBLIC_REPO_URL = "https://github.com/Jekoor/Jekoor.git"

GPU_STAGES = {"train-2b", "sft", "eval"}

WORK = os.environ.get("KAGGLE_WORKING", "/kaggle/working")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.join(WORK, "Jekoor")


def run(cmd, cwd=None):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=cwd)


def ensure_code():
    os.makedirs(WORK, exist_ok=True)
    if not REPO_URL:
        # Kaggle may execute the uploaded code from a subdirectory (observed
        # /kaggle/src/script.py), while the bundle sits one level up. Locate
        # the bundled scripts directory instead of assuming HERE is the root.
        candidates = [
            HERE,
            os.path.dirname(HERE),
            "/kaggle",
            os.path.join(HERE, "kaggle"),
            os.path.join(os.path.dirname(HERE), "kaggle"),
            "/kaggle/src/kaggle",
        ]
        for base in candidates:
            if os.path.isfile(os.path.join(base, "scripts", "run_kaggle.py")):
                os.chdir(base)
                return
        # If this is a Kaggle script kernel, print what was uploaded so the
        # next failure names the actual path instead of guessing.
        print("bundle candidates:", [(b, os.path.isfile(os.path.join(b, "scripts", "run_kaggle.py"))) for b in candidates], flush=True)
        for root, dirs, files in os.walk("/kaggle"):
            if "scripts" in dirs and os.path.isfile(os.path.join(root, "scripts", "run_kaggle.py")):
                print("bundle found at", root, flush=True)
                os.chdir(root)
                return
        # Kaggle script kernels sometimes upload only the code file. Fall back
        # to the public repo so the bundle gap cannot stop the run.
        print("bundled files not found; falling back to", PUBLIC_REPO_URL, flush=True)
        if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
            run(["git", "clone", "--depth", "1", PUBLIC_REPO_URL, REPO_DIR])
        else:
            run(["git", "fetch", "--depth", "1", "origin", REPO_REF], cwd=REPO_DIR)
            run(["git", "checkout", "--force", REPO_REF], cwd=REPO_DIR)
        os.chdir(REPO_DIR)
        return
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
    ensure_code()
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
    base = ["scripts/run_kaggle.py", "--stage", STAGE]
    if not RESUME:
        base.append("--no-resume")
    if STAGE in GPU_STAGES:
        # Use both T4s on Kaggle's T4x2 instances (F-001).
        cmd = ["accelerate", "launch", "--num_processes", "2"] + base
    else:
        cmd = [sys.executable] + base
    cmd += shlex.split(EXTRA_ARGS)
    print("running:", " ".join(cmd), flush=True)
    run(cmd, cwd=REPO_DIR if REPO_URL else os.getcwd())


if __name__ == "__main__":
    main()