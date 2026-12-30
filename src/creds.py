"""Read the Kaggle credential dataset without printing secrets."""
import os

HF_TOKEN_PATHS = [
    "/kaggle/input/jekoor-creds/hf.token",
    "/kaggle/input/jekoor-creds/hf_token",
    "/kaggle/input/jekoor-creds/hf.env",
    os.path.expanduser("~/.cache/jekoor/hf.token"),
]


def load_kaggle_hf_token() -> str | None:
    for path in HF_TOKEN_PATHS:
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read().strip()
            token = raw
            if path.endswith(".env"):
                for line in raw.splitlines():
                    line = line.strip()
                    if line.startswith("HF_TOKEN=") and not line.startswith("HF_TOKEN::"):
                        token = line.split("=", 1)[1].strip().strip('"').strip("'")
                        break
            if token:
                os.environ["HF_TOKEN"] = token
                return token
        except FileNotFoundError:
            continue
    return None
