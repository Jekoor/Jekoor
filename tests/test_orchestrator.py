import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.orchestrator import build_plan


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
