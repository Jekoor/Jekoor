# Stage: sft

## Purpose
Instruction/chat fine-tuning from the pretrained base with completion-only loss.

## Isolation / artifacts
- Base: `Jekoor/jekoor-80m-base-2b` (pretrained base target).
- SFT output: `Jekoor/jekoor-80m-sft-2b`.
- Local: `/kaggle/working/outputs/sft`.
- Kernel: `jekoor-sft` (T4 x2). Smoke does not create SFT artifacts.

## Config
`configs/sft.yaml`: Cendol v1 (Apache-2.0), max 20,000 samples, max length 1024,
1 epoch, lr 5e-5, batch 4, grad accum 4, fp16, TRL `SFTTrainer` with
`completion_only_loss=True`.

## Run
```bash
python scripts/run_kaggle.py --stage sft --dry-run
python scripts/run_kaggle.py --stage sft --resume
```

## Gates
- Cendol parquet load returns non-empty rows; empty data raises.
- Prompt/completion formatting and completion-only loss are active.
- Checkpoint/resume works; final model/tokenizer upload succeeds.
- Eval compares BPB/generation against base; no claim of full SFT quality yet.

## Current status
- Full SFT has not been run. SFT code/configuration is isolated and tested for
  CLI/config; the actual Cendol training run remains for the project owner.

<!-- jekoor:status:start -->
- status: not run
- evidence: Cendol config/code
<!-- jekoor:status:end -->
