# Stage: eval

## Purpose
Measure holdout BPB, cloze accuracy, and generation samples; optionally integrate
a downstream suite/gate.

## Isolation / artifacts
- Base model: `Jekoor/jekoor-80m-base-2b` (or a local checkpoint).
- Data: `Jekoor/jekoor-80m-data-2b` holdout (fetched to
  `/kaggle/working/outputs/data/holdout`).
- Output: `/kaggle/working/outputs/eval/eval.json`.
- Kernel: `jekoor-eval` (T4 x2). Smoke uses its tiny model/data and separate paths.

## Config
`configs/eval.yaml`: max 20 batches, tokenizer from data bundle, BPB primary,
cloze and generation samples.

## Run
```bash
python scripts/run_kaggle.py --stage eval --dry-run
python scripts/run_kaggle.py --stage eval
python scripts/evaluate.py --model <model> --data <holdout> --out eval.json \
  --tokenizer <tokenizer> --max-batches 20
```

## Gates
- Eval JSON contains BPB, cloze, and samples with model/data identifiers.
- BPB is bits/byte (NLL/log2 / UTF-8 bytes), not bits/token.
- Fail loudly on missing model/data/tokenizer; no dummy fallback.

## Current status
- Full eval has not been run. The evaluator is implemented and covered by the
  smoke eval path (BPB ≈1.90 on the tiny smoke model).

<!-- jekoor:status:start -->
- status: not run
- evidence: evaluator/smoke path
<!-- jekoor:status:end -->
