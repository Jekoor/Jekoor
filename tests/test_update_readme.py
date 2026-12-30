import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _status(tmp_path, **overrides):
    data = {
        "stages": {
            "data": {"status": "exists", "evidence": "manifest"},
            "smoke": {"status": "passing", "evidence": "smoke test"},
            "train-2b": {"status": "not run", "evidence": "config only"},
            "sft": {"status": "not run", "evidence": "config only"},
            "eval": {"status": "not run", "evidence": "config only"},
        }
    }
    data["stages"].update(overrides)
    p = tmp_path / "status.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_update_readme_preserves_manual_text_and_checks(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Title\n\nManual intro.\n\n<!-- jekoor:status:start -->\nold\n<!-- jekoor:status:end -->\n\nManual outro.\n",
        encoding="utf-8",
    )
    docs = tmp_path / "docs/stages"
    for stage in ["data", "smoke", "train-2b", "sft", "eval"]:
        _write(docs / f"{stage}.md", f"# {stage}\n\nManual {stage}.\n\n<!-- jekoor:status:start -->\nold\n<!-- jekoor:status:end -->\n")
    status = _status(tmp_path)
    r = subprocess.run([PY, str(ROOT / "scripts/update_readme.py"), "--status-json", str(status), "--readme", str(readme), "--stage-docs", str(docs)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    text = readme.read_text()
    assert "Manual intro." in text and "Manual outro." in text
    assert "| `data` | exists | manifest |" in text
    assert "<!-- jekoor:status:start -->" in text
    r2 = subprocess.run([PY, str(ROOT / "scripts/update_readme.py"), "--status-json", str(status), "--readme", str(readme), "--stage-docs", str(docs), "--check"], capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr
    # changing status should fail --check until committed
    status2 = _status(tmp_path, data={"status": "new", "evidence": "changed"})
    r3 = subprocess.run([PY, str(ROOT / "scripts/update_readme.py"), "--status-json", str(status2), "--readme", str(readme), "--stage-docs", str(docs), "--check"], capture_output=True, text=True)
    assert r3.returncode != 0
