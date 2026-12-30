# Stage: smoke

## Purpose
End-to-end CI/scale test with a tiny model and a 200k-token data target. It must
never touch production data/base/checkpoint/SFT repos or outputs.

## Isolation
- Local: `/kaggle/working/outputs/smoke/data`, `/kaggle/working/outputs/smoke/base`.
- Hub: `Jekoor/jekoor-80m-smoke-data-200k`, `Jekoor/jekoor-80m-smoke-base`,
  `Jekoor/jekoor-80m-smoke-checkpoints`.
- Kernel: `jekoor-smoke` (CPU).
- The full 80M config is not used for smoke; the tiny model is 98,624 params.

## Run
```bash
python scripts/run_kaggle.py --stage smoke --dry-run
python scripts/run_kaggle.py --stage smoke
python scripts/smoke_test.py   # local CPU: tokenizer/pack/train/resume/eval + params
```

## Gates
- Smoke train 5->12 steps with loss decrease and successful resume.
- Eval BPB and full parameter count print.
- No production repo/output path appears in the plan.
- CI `pytest` and `scripts/smoke_test.py` pass.

## Current status
- Local smoke passes: 5->12 steps, loss ≈4.99 -> ≈4.32, BPB ≈1.90, tiny
  params 98,624; full config 79,842,048.
- Kaggle smoke kernel has been run previously, but this repo's current CI is the
  source of truth for the automated smoke path.

<!-- jekoor:status:start -->
- status: passing
- evidence: 5->12 steps, BPB ≈1.90
- metrics: {"bpb": 1.9, "params": 98624}
<!-- jekoor:status:end -->
