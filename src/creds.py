"""Read the Kaggle credential dataset without printing secrets."""
import json
import os

HF_TOKEN_PATHS = [
    "/kaggle/input/jekoor-creds/hf.token",
    "/kaggle/input/jekoor-creds/hf_token",
    "/kaggle/input/jekoor-creds/hf.env",
    os.path.expanduser("~/.cache/jekoor/hf.token"),
]


def _token_from_env(raw: str) -> str | None:
    text = raw.strip()
    if not text:
        return None
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            value = data.get("HF_TOKEN") or data.get("hf_token")
            if value:
                return str(value).strip()
    except Exception:
        pass
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" in line:
            key, value = line.split("=", 1)
            if key.strip().upper() == "HF_TOKEN":
                value = value.strip().strip('"').strip("'")
                return value or None
            continue
        if ":" in line:
            key, value = line.split(":", 1)
            if key.strip().upper() == "HF_TOKEN":
                value = value.strip()
                while value.startswith(":"):
                    value = value[1:]
                return value.strip('"').strip("'") or None
    # A bare token file (not .env) is still valid.
    if "=" not in text and ":" not in text:
        return text
    return None


def _candidate_paths():
    seen = set()
    for path in HF_TOKEN_PATHS:
        if path not in seen:
            seen.add(path)
            yield path
    root = "/kaggle/input"
    if os.path.isdir(root):
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                if name in ("hf.env", "hf.token", "hf_token"):
                    path = os.path.join(dirpath, name)
                    if path not in seen:
                        seen.add(path)
                        yield path


def load_kaggle_hf_token() -> str | None:
    for path in _candidate_paths():
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read()
            token = _token_from_env(raw)
            if token:
                os.environ["HF_TOKEN"] = token
                print(f"HF token loaded from {path}", flush=True)
                return token
        except FileNotFoundError:
            continue
    print("WARNING: no HF token found in Kaggle credential paths", flush=True)
    return None
