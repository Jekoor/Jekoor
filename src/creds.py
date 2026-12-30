"""Read the Kaggle credential dataset without printing secrets."""
import os

HF_TOKEN_PATHS = [
    "/kaggle/input/jekoor-creds/hf.token",
    "/kaggle/input/jekoor-creds/hf_token",
    os.path.expanduser("~/.cache/jekoor/hf.token"),
]


def load_kaggle_hf_token() -> str | None:
    for path in HF_TOKEN_PATHS:
        try:
            with open(path, "r", encoding="utf-8") as f:
                token = f.read().strip()
            if token:
                os.environ["HF_TOKEN"] = token
                return token
        except FileNotFoundError:
            continue
    return None
