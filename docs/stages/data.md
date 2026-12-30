# Stage: data

## Purpose
Collect, filter, deduplicate, tokenize, pack, and hold out Indonesian text. This
stage is CPU-only and does not train a model.

## Inputs / outputs
- Inputs: public sources listed in `PLAN.md` (FineWeb2-HQ `ind_Latn`, Common
  Corpus with per-document license filtering, HPLT v3.0 `ind_Latn`, Wikidata
  Indonesian verbalizations).
- Outputs: `data/tokenizer/`, `data/train/shard_*.npy` (uint16), `data/holdout/`,
  `data/shards.jsonl`, `data/manifest.json`, `data/data_card.md`, and the dedup
  index under `data/dedup/`.
- Hub target: `Jekoor/jekoor-80m-data-2b` (production). The old bundle was
  deleted; the first run auto-creates this repo. Smoke data target is separate:
  `Jekoor/jekoor-80m-smoke-data-200k`.

## Config
`configs/data.yaml`: target 2,000,000,000 tokens, max docs 2,000,000, seq 2048,
vocab 16,384, dedup threshold 0.75 / 128 perms / 5-gram. Tokenizer candidates
are recorded in `PLAN.md` but only 16,384 is locked by current configs.

## Run
```bash
# local/Kaggle data stage (fresh first run; resume if manifest/tokenizer exist)
python scripts/run_kaggle.py --stage data
python scripts/run_kaggle.py --stage data --resume   # valid only with manifest/tokenizer
# direct:
python scripts/prepare_data.py --out-dir /kaggle/working/outputs/data \
  --tokenizer-dir /kaggle/working/outputs/data/tokenizer \
  --hf-repo Jekoor/jekoor-80m-data-2b
```

The first data run must not pass `--resume-data/--skip-tokenizer`. With the
repo missing, `resume=true` now falls back to a fresh run and auto-creates the
same repo; resume only happens when the Hub dataset exists.

## Gates / success criteria
- Non-zero manifest `tokens`; every train shard is uint16 with seq 2048 rows.
- Holdout exists and is disjoint by dedup index; manifest source counts and
  `tokens` match the packed shards.
- Dedup index present; no exact/near duplicate in the built bundle.
- Upload succeeds; `manifest.json` is readable and contains `data_card.md`.

## Current status
- `Jekoor/jekoor-80m-data-2b` was deleted (old 198,656 train / 272,384 holdout
  bundle, no dedup index). The first run recreates it with a fresh bundle.
- The full 2B build has not been run.

<!-- jekoor:status:start -->
- status: not run
<!-- jekoor:status:end -->
