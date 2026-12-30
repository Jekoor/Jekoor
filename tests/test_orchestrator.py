import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.orchestrator import _repo_exists, _train_payload, build_plan


def test_smoke_uses_isolated_repos_and_cpu():
    args = SimpleNamespace(
        stage="smoke", smoke=True, target_tokens=None, max_steps=None,
        tokenizer_vocab=16384, data_dir=None, out_dir=None, sft_dir=None,
        hf_repo=None, hf_ckpt_repo=None, sft_repo=None,
        resume=True, dry_run=True,
    )
    plan = build_plan("smoke", args)
    assert plan["mode"] == "CPU"
    joined = " ".join(" ".join(c) for c in plan["commands"])
    assert "Jekoor/jekoor-80m-smoke-data-200k" in joined
    assert "Jekoor/jekoor-80m-smoke-base" in joined
    assert "Jekoor/jekoor-80m-smoke-checkpoints" in joined
    assert "Jekoor/jekoor-80m-data-2b" not in joined
    assert "Jekoor/jekoor-80m-base-2b" not in joined
    assert "Jekoor/jekoor-80m-checkpoints" not in joined
    assert any("prepare_data" in " ".join(c) for c in plan["commands"])
    assert any("train" in " ".join(c) for c in plan["commands"])
    assert any("evaluate.py" in " ".join(c) for c in plan["commands"])


def test_data_stage_is_data_only():
    args = SimpleNamespace(
        stage="data", smoke=False, target_tokens=None, max_steps=None,
        tokenizer_vocab=16384, data_dir=None, out_dir=None, sft_dir=None,
        hf_repo=None, hf_ckpt_repo=None, sft_repo=None,
        resume=False, dry_run=True,
    )
    plan = build_plan("data", args)
    assert plan["mode"] == "CPU"
    assert len(plan["commands"]) == 1
    assert "prepare_data.py" in " ".join(plan["commands"][0])


def test_train_2b_isolated_and_fetches_data():
    args = SimpleNamespace(
        stage="train-2b", smoke=False, target_tokens=None, max_steps=None,
        tokenizer_vocab=16384, data_dir=None, out_dir=None, sft_dir=None,
        hf_repo=None, hf_ckpt_repo=None, sft_repo=None,
        resume=True, dry_run=True,
    )
    plan = build_plan("train-2b", args)
    assert plan["mode"] == "T4"
    assert len(plan["commands"]) == 2
    assert "fetch_data.py" in " ".join(plan["commands"][0])
    joined = " ".join(" ".join(c) for c in plan["commands"])
    assert "Jekoor/jekoor-80m-data-2b" in joined
    assert "Jekoor/jekoor-80m-base-2b" in joined
    assert "Jekoor/jekoor-80m-checkpoints" in joined
    assert "jekoor-80m-smoke" not in joined


def test_sft_and_eval_are_isolated():
    args = SimpleNamespace(
        stage="sft", smoke=False, target_tokens=None, max_steps=None,
        tokenizer_vocab=16384, data_dir=None, out_dir=None, sft_dir=None,
        hf_repo=None, hf_ckpt_repo=None, sft_repo=None,
        resume=True, dry_run=True,
    )
    plan = build_plan("sft", args)
    assert plan["mode"] == "T4"
    assert len(plan["commands"]) == 1
    joined = " ".join(" ".join(c) for c in plan["commands"])
    assert "Jekoor/jekoor-80m-sft-2b" in joined
    assert "Jekoor/jekoor-80m-base-2b" in joined
    assert "jekoor-80m-smoke" not in joined

    args.stage = "eval"
    plan = build_plan("eval", args)
    assert len(plan["commands"]) == 2
    joined = " ".join(" ".join(c) for c in plan["commands"])
    assert "Jekoor/jekoor-80m-data-2b" in joined
    assert "Jekoor/jekoor-80m-base-2b" in joined
    assert "evaluate.py" in joined

def test_train_payload_contains_top_level_model_and_overrides(tmp_path):
    import yaml
    cfg = yaml.safe_load(open("configs/smoke.yaml"))
    args = SimpleNamespace(target_tokens=12345, max_steps=15)
    payload, train_cfg = _train_payload(cfg, "smoke", args)
    assert "model" in payload
    assert "model" not in train_cfg
    assert train_cfg["max_tokens"] == 12345
    assert train_cfg["max_steps"] == 15
    assert payload["train"]["max_steps"] == 15


def test_repo_exists_uses_model_type_for_checkpoints(monkeypatch):
    calls = []
    class FakeApi:
        def __init__(self, token=None): pass
        def repo_exists(self, repo, repo_type):
            calls.append((repo, repo_type))
            return True
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token=None: FakeApi())
    assert _repo_exists("Jekoor/jekoor-80m-checkpoints", None, repo_type="model")
    assert calls == [("Jekoor/jekoor-80m-checkpoints", "model")]

def test_workflows_export_kernel_and_status_default():
    batch = Path(".github/workflows/kaggle-batch.yml").read_text()
    assert "export KERNEL_NAME" in batch
    status = Path(".github/workflows/kaggle-status.yml").read_text()
    assert 'default: "aryaseptiananggara/jekoor-smoke"' in status

def test_train_payload_train_2b_uses_model_top_level(tmp_path):
    import yaml
    cfg = yaml.safe_load(open("configs/train.yaml"))
    args = SimpleNamespace(target_tokens=12345, max_steps=15)
    payload, train_cfg = _train_payload(cfg, "train-2b", args)
    assert "model" in payload
    assert train_cfg["max_tokens"] == 12345
    assert train_cfg["max_steps"] == 15
    assert "model" not in train_cfg

def test_data_stage_hf_repo_override(tmp_path):
    args = SimpleNamespace(
        stage="data", smoke=False, target_tokens=None, max_steps=None,
        tokenizer_vocab=16384, data_dir=None, out_dir=None, sft_dir=None,
        hf_repo="Jekoor/jekoor-80m-data-2b-v2", hf_ckpt_repo=None, sft_repo=None,
        resume=False, dry_run=True,
    )
    plan = build_plan("data", args)
    cmd = " ".join(plan["commands"][0])
    assert "--hf-repo Jekoor/jekoor-80m-data-2b-v2" in cmd
    assert "--hf-repo Jekoor/jekoor-80m-data-2b " not in cmd

def test_data_stage_resume_requires_existing_hf_repo(tmp_path, monkeypatch):
    args = SimpleNamespace(
        stage="data", smoke=False, target_tokens=None, max_steps=None,
        tokenizer_vocab=16384, data_dir=str(tmp_path / "data"), out_dir=None, sft_dir=None,
        hf_repo="Jekoor/jekoor-80m-data-2b", hf_ckpt_repo=None, sft_repo=None,
        resume=True, dry_run=True,
    )
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("src.orchestrator._repo_exists", lambda *a, **k: False)
    plan = build_plan("data", args)
    assert "--resume-data" not in " ".join(plan["commands"][0])


def test_data_stage_resumes_when_hf_repo_exists(tmp_path, monkeypatch):
    args = SimpleNamespace(
        stage="data", smoke=False, target_tokens=None, max_steps=None,
        tokenizer_vocab=16384, data_dir=str(tmp_path / "data"), out_dir=None, sft_dir=None,
        hf_repo="Jekoor/jekoor-80m-data-2b", hf_ckpt_repo=None, sft_repo=None,
        resume=True, dry_run=True,
    )
    (tmp_path / "data").mkdir()
    monkeypatch.setattr("src.orchestrator._repo_exists", lambda *a, **k: True)
    plan = build_plan("data", args)
    assert "--resume-data" in " ".join(plan["commands"][0])
