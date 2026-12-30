# Decisions and evidence

Last updated: 2026-12-30. This file records the primary-source checks behind
non-obvious choices. If `PLAN.md`, this file, and real library behavior differ,
the newest primary-source behavior wins; update the code/docs and report it.

## Architecture and scale

- Full model: HF `LlamaConfig` with `d_model=768`, `n_layers=12`, `n_heads=12`,
  `n_kv_heads=12`, `ffn_dim=1408`, vocab 16,384, seq 2048, tied embeddings.
  `scripts/smoke_test.py` prints **79,842,048** parameters. The smoke model is a
  separate tiny architecture (64/2/4/128, vocab 16,384) with 98,624 params.
- T4 training uses fp16 (no native bf16 on T4). Full config uses batch 4,
  grad accum 2, seq 2048; nominal 2B-token schedule is ~244,141 microbatches
  and ~122,071 optimizer steps at batch 4/accum 2 (not a run result).
- Checkpoints store model weights, optimizer, scheduler, scaler, RNG, and
  `progress.json`; `latest/` is replaced atomically and old checkpoints are
  pruned. Resume loads prepared model/optimizer/scheduler, then model weights
  from `latest/model.safetensors` (tied `lm_head` is intentionally not
  duplicated).

## Data sources and schema

- FineWeb2-HQ `epfml/FineWeb2-HQ`, config `ind_Latn`: 120 parquet files under
  `ind_Latn/`; columns include `text`, `id`, `date`, `dump`, `embeddings`,
  `file_path`, `language`, `language_score`, `language_script`,
  `minhash_cluster_size`, `top_langs`, `url`, `quality_score`. License tag
  observed: `odc-by`; plus Common Crawl terms.
- PleIAs/common_corpus: 10,020 repo files, parquet under `common_corpus_*/`;
  columns include `text`, `license`, `language`, and doc metadata. The loader
  filters per document to permissive licenses and Indonesian language; this is
  how CC BY-SA/NC documents are kept out.
- HPLT v3.0 `ind_Latn`: official page/paper specify WDS bins 10-5 and CC0
  packaging; the loader reads `data.hplt-project.org/three/sorted/ind_Latn.map`
  and streams ZST JSONL. HPLT is not hosted on the Hub.
- Cendol Collection v1 `indonlp/cendol_collection_v1`: 31 repo files / 29 parquet
  shards; columns are `dataset_name, subset_name, prompt_id, template_name,
  dataset_key, input, output`. SFT loader maps `input` to prompt and `output`
  to completion.
- The old `Jekoor/jekoor-80m-data-2b` bundle (198,656 train / 272,384 holdout
  tokens, target 200k, 1 shard, no dedup index) was deleted on request. The
  first data run auto-creates the same repo name with a fresh bundle. The 2B
  data build has not been run.

## Resume and failures

- `src/train.py` refuses to resume when the local offset exceeds the dataset; it
  no longer loops on an exhausted dataloader. It also no longer silently starts
  from scratch when a checkpoint is requested but unreadable.
- `scripts/prepare_data.py` requires an existing tokenizer on `--resume-data`;
  changing tokenizer identity on packed shards is a hard error. The dedup index
  is persisted and restored; duplicates are not reintroduced after resume.
- `--skip-tokenizer` only appears when the tokenizer exists and resume is valid.
  A clean data run does not pass `--resume-data/--skip-tokenizer`.
- Missing data/tokenizer/checkpoint inputs fail loudly. There is no dummy-data
  fallback.

## Test evidence

- `pytest -q`: **38 passed** (pack/dedup/prepare/orchestrator/train grad-accum/resume,
  README status simulation, stage isolation).
- `python scripts/smoke_test.py`: tiny smoke 5->12 steps, loss ≈4.99 -> ≈4.32,
  BPB ≈1.59; full parameter count 79,842,048.
- `scripts/run_kaggle.py --stage {data,smoke,train-2b,sft,eval} --dry-run`
  returns one isolated command list per stage. Smoke uses only
  `jekoor-80m-smoke-*` repos; data/train-2b/sft/eval use production targets.

## Quota mixing, spillover, resume, and training order

- `configs/data.yaml` uses token weights `fineweb2_hq 0.55`, `common_corpus
  0.25`, `hplt3 0.15`, `wikidata 0.05`; `scripts/prepare_data.py` computes
  quotas with the largest-remainder method so they sum exactly to
  `target_tokens` (at 2B: 1.1B / 500M / 300M / 100M). `--weights` and
  `--fill-shortfall` / `--no-fill-shortfall` / `--chunk-tokens` allow Q4
  candidates without editing code.
- `--fill-shortfall` is on by default. A source is stopped at its quota; if an
  iterator exhausts early, the remaining budget is reassigned to fallback
  sources (`fineweb2_hq -> hplt3 -> common_corpus -> wikidata`) and may exceed
  that source's nominal quota. Exhausted sources are excluded from later passes
  so the same iterator is not replayed indefinitely.
- Resume is backward compatible with old `manifest.json`/shards: source actuals
  are read from `actual_tokens`/`tokens`; a source at or above its quota is
  skipped and its shards are kept. Old waterfall records above quota are
  preserved with `overflow_tokens`; the manifest records `quota`,
  `actual_tokens`, `overflow_tokens`, and per-source `actual_shares`.
  If the dedup index is missing (old bundle), resume starts a fresh dedup
  index instead of failing; old shards are not deleted. Completed chunks are
  flushed/uploaded every `--chunk-tokens` (default 200M); a mid-chunk kill
  loses only that in-flight chunk, while completed shards/manifests survive.
  On resume a source is re-read from its beginning and the dedup index skips
  already-counted texts; this is the trade-off for not rewriting old shards.
- Training order is source-interleaved, not source-blocked.
  `src/mixed_sampler.py` reads `shards.jsonl`, builds contiguous index ranges
  per source, and uses a deterministic weighted fair queue (`1/weight` pickup
  increments). `src/train.py` starts it at
  `start_step * batch_size * grad_accum`, so resume skips exactly the samples
  already consumed and does not repeat/skip. Old shards without a `source`
  tag fall back to one sequential group; new source-contiguous shards get
  source weights from `manifest.quotas` (fallback: actual shares).
- The new data packer tags each shard with `source` and flushes per source.
  Old shards remain readable without rewriting.

## Verified audit fixes

- Orchestrator now writes the modified payload (top-level `model`, `train`
  overrides) to the temp training config; previously only the original `cfg`
  was written, so `src/train.py` crashed with `KeyError: 'model'` and CLI
  `--max-steps/--target-tokens` were silently ignored.
- `kaggle-batch.yml` exports `KERNEL_NAME` before the Python block; previously
  it was a shell-only variable and `os.environ["KERNEL_NAME"]` raised
  `KeyError`.
- `src/train.py` determines the resume offset before preparation, builds one
  `accelerator.prepare(model, optimizer, sched, dl)` call, and only then calls
  `accelerator.load_state`; `max_steps=-1` is treated as 0/unbounded instead of
  truthy (old code stopped after one step).
- `_repo_exists(..., repo_type="model")` is used for checkpoint repos; the
  old default dataset type made HF auto-resume never fire.
- Tokenizer uses `ByteLevel` pre-tokenizer/decoder (round-trips spaces), and
  `TokenPacker` avoids duplicating the post-processor `<eos>`, retains the
  remainder in `_flush`, and writes complete sequences without dropping
  in-progress tokens.
- Wikidata SPARQL selects `?p31Label` etc. and verbalizes localized labels,
  falling back to URIs only when a label is missing.
- `evaluate_bpb` multiplies the shifted LM loss by `N-1`; `cloze_accuracy`
  skips length 20 instead of calling `torch.randint(10, 10)`.

## License / third party

Code: MIT (see LICENSE). Model weights are not released by this repository.
Training data retains each source license; the data card records the source mix.
FineWeb2-HQ ODC-By/Common Crawl, Common Corpus per-document licenses, HPLT CC0,
Wikidata CC0 structured data, and Cendol Apache-2.0 are the relevant upstream
terms. CC BY-SA/NC content is filtered/avoided. Do not relicense weights or data
without checking each source revision.
