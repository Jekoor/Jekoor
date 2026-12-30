# Jekoor 80M

Bahasa Indonesia, **79,842,048 parameter** (HF Llama, tied embeddings): d_model
768, 12 layer, 12 head, FFN 1408 SwiGLU, vocab 16,384, RoPE, RMSNorm, seq
2048, fp16 on T4. This repository contains the full pipeline, configs, isolated
stages, tests, and documentation. It does **not** contain a completed 2B
pretraining/SFT/eval run; those executions are left to the project owner.

## Status

- **data:** production dataset target exists at `Jekoor/jekoor-80m-data-2b` with
  198,656 train / 272,384 holdout tokens (200k smoke-scale), not 2B. The 2B data
  build has not been run.
- **smoke:** local CPU smoke passes (tiny 98,624-param model; 5->12 steps; BPB
  ≈1.90; full config 79,842,048 params). Kaggle smoke target is isolated.
- **train / sft / eval:** full executions not run. Production target repos
  `Jekoor/jekoor-80m-base-2b`, `Jekoor/jekoor-80m-checkpoints`, and
  `Jekoor/jekoor-80m-sft-2b` are **not present**; they must not be recreated by
  smoke tests. See `docs/decisions.md` and `PROGRESS.md`.

<!-- jekoor:status:start -->
| stage | status | evidence / current facts |
|---|---|---|
| `data` | 200k bundle exists | 198,656 train / 272,384 holdout; 2B not run |
| `smoke` | passing | 5->12 steps, BPB ≈1.90 |
| `train-2b` | not run | full config/tested loop |
| `sft` | not run | Cendol config/code |
| `eval` | not run | evaluator/smoke path |
<!-- jekoor:status:end -->

## Architecture and stack

- Data: parquet readers with per-document license/language filters, exact +
  MinHash/LSH dedup, BPE tokenizer (`tokenizers`), uint16 packing, manifest,
  holdout, and HF dataset upload/resume.
- Pretraining: HF `LlamaForCausalLM` + `accelerate` (DDP, fp16, grad
  accumulation, checkpoint/resume, HF upload). T4 uses fp16, not bf16.
- SFT: TRL `SFTTrainer` with `completion_only_loss=True` and Cendol v1 parquet
  input/output mapping; fails loudly on empty data.
- Eval: custom BPB (bits/byte), cloze, generation samples; `lm-eval` suite is
  available for downstream gating.
- Orchestration: `scripts/run_kaggle.py` + `src/orchestrator.py` selects one
  stage config, local outputs, and HF repos per stage.

## Stage isolation

| stage | local output | data repo | model repo | kernel / mode |
|---|---|---|---|---|
| `data` | `/kaggle/working/outputs/data` | `Jekoor/jekoor-80m-data-2b` | — | `jekoor-data` / CPU |
| `smoke` | `/kaggle/working/outputs/smoke/*` | `Jekoor/jekoor-80m-smoke-data-200k` | `jekoor-80m-smoke-base` / `-checkpoints` | `jekoor-smoke` / CPU |
| `train-2b` | `/kaggle/working/outputs/base` | `Jekoor/jekoor-80m-data-2b` | `Jekoor/jekoor-80m-base-2b` / `-checkpoints` | `jekoor-train-2b` / T4 |
| `sft` | `/kaggle/working/outputs/sft` | data bundle fetched | `Jekoor/jekoor-80m-sft-2b` | `jekoor-sft` / T4 |
| `eval` | `/kaggle/working/outputs/eval` | `Jekoor/jekoor-80m-data-2b` | `Jekoor/jekoor-80m-base-2b` | `jekoor-eval` / T4 |

Smoke never uses production data/base/checkpoint repos or output paths. The
production base/checkpoint/SFT repos were deleted after smoke testing and are not
recreated by smoke.

## Quickstart

```bash
# local CPU smoke: tokenizer/pack/train/resume/eval + full param count
python scripts/smoke_test.py

# inspect a stage plan without executing it
python scripts/run_kaggle.py --stage smoke --dry-run
python scripts/run_kaggle.py --stage data --dry-run
python scripts/run_kaggle.py --stage train-2b --dry-run
python scripts/run_kaggle.py --stage sft --dry-run
python scripts/run_kaggle.py --stage eval --dry-run

# run one stage (Kaggle kernel; or locally with the same CLI)
python scripts/run_kaggle.py --stage smoke
python scripts/run_kaggle.py --stage data
python scripts/run_kaggle.py --stage train-2b --resume
python scripts/run_kaggle.py --stage sft --resume
python scripts/run_kaggle.py --stage eval
```

Kaggle dispatch is manual (`workflow_dispatch`) via
`.github/workflows/kaggle-batch.yml`; `data`/`smoke` are CPU, the rest use T4.
The workflow rewrites `kaggle/run.py` constants, pushes a per-stage kernel, and
writes a summary without holding a GitHub runner.

## Reproducibility / tests

- `pytest -q` covers tokenizer/pack/dedup/prepare/orchestrator/train grad-accum
  and resume; `scripts/smoke_test.py` covers the full tiny pipeline and the
  79,842,048 full parameter count.
- `scripts/run_kaggle.py --stage <stage> --dry-run` validates command construction.
- Seeds, config hashes, manifests, and `progress.json` are written; resume loads
  model weights, optimizer, scheduler, scaler, and RNG. Missing checkpoints fail
  loudly; there is no dummy-data fallback.
- See `docs/decisions.md` for evidence/links and `docs/stages/` for per-stage
  inputs, outputs, configs, gates, and status.

## Auto-updating README

`.github/workflows/update-readme.yml` (manual dispatch / schedule) writes managed
status blocks from a JSON status file and opens a PR. It does not push directly to
`main`, so branch protection remains intact. Manual prose outside the
`<!-- jekoor:status:start/end -->` markers is not touched. Verify with:

```bash
python scripts/update_readme.py --status-json status.json --check
```

## License

Code: MIT (`LICENSE`). Dataset/model/third-party terms are separate; see
`docs/decisions.md` and the generated data card. FineWeb2-HQ ODC-By/Common Crawl,
Common Corpus per-document licenses, HPLT CC0, Wikidata CC0 structured data, and
Cendol Apache-2.0 apply; CC BY-SA/NC content is filtered/avoided. Do not assume
MIT covers weights or data.

## Repository layout

- `src/` core library: data sources, filters, tokenizer, packing, dedup, model,
  training, SFT, evaluation, credentials, orchestrator.
- `scripts/` CLIs: data prep, Kaggle dispatch, smoke, eval, README updater, fetch.
- `configs/` per-stage YAML; `kaggle/` kernel bootstrap and metadata.
- `tests/` pytest integration/unit tests; `.github/workflows/` CI and README updater.
- `docs/` decisions and per-stage documentation; `PROGRESS.md` history.

See `PLAN.md` for locked design facts and `PROGRESS.md` for run history.
