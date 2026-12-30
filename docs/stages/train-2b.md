# Stage: train (pretraining base 2B+)

## Purpose
Full 80M-parameter Indonesian LM pretraining on the prepared 2B-token bundle.

## Isolation / artifacts
- Data: `Jekoor/jekoor-80m-data-2b` (fetched before training).
- Base: `Jekoor/jekoor-80m-base-2b`; checkpoints:
  `Jekoor/jekoor-80m-checkpoints`.
- Local: `/kaggle/working/outputs/data`, `/kaggle/working/outputs/base/ckpt`.
- Kernel: `jekoor-train-2b` (T4 x2). The production base/checkpoint repos were
  deleted after smoke testing and must not be recreated by smoke tests.

## Config
`configs/train.yaml`: full model from `configs/model.yaml`, fp16, batch 4,
grad accum 2, seq 2048, lr 3e-4, cosine/min-lr, grad clip 1.0, save every
1000 steps / 30 min / 500M tokens, HF upload of `latest` and final.

## Run
```bash
python scripts/run_kaggle.py --stage train-2b --dry-run
python scripts/run_kaggle.py --stage train-2b --resume
```

## Gates
- Loss decreases; no NaN/Inf; checkpoint `progress.json` advances.
- Resume from local/HF continues at the recorded step/tokens and reloads model
  weights (not only optimizer).
- Periodic HF checkpoint upload and final base upload succeed.
- Eval on holdout BPB is within an acceptable trend; no silent fallback.

## Current status
- Full 2B pretraining has not been run. The repo contains production configs and
  an isolated, tested training loop; it does not contain a fake 2B model.

<!-- jekoor:status:start -->
- status: not run
- evidence: full config/tested loop
<!-- jekoor:status:end -->
