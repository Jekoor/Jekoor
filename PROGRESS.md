# PROGRESS Jekoor 80M

## 2026-12-30 — M0 setup
- Read PLAN.md; cloned `Jekoor/Jekoor`.
- GitHub token klasik bekerja (commit PLAN.md `94f8d42`).
- HF token di `jekoor-creds` valid (`aryasptn-a`), admin org `Jekoor`; upload target `Jekoor/...`.
- Kaggle GPU T4x2 terverifikasi (torch 2.11+cu130, 2 devices).
- Disk lokal ~14 GB; venv CPU dibuat.

## M1 data — smoke
- Tokenizer BPE 32k dilatih; 71k token train; 512k token holdout (smoke kecil).
- MinHash/LSH + filter PII/toxicity/quality tersedia.
- Full 2B belum dijalankan; Common Corpus streaming OOM lokal.
- HPLT v3.0 tidak di-host HF; unduh dari situs resmi. Indo-Instruct-v1 tidak ditemukan.

## M2 refactor stack
- `datatrove==0.11` terpasang; `requirements.txt` mencakup transformers, trl, datatrove, accelerate, datasets, tokenizers, safetensors, zstandard, lm-eval.
- Tokenizer BPE + `PreTrainedTokenizerFast`; helper `vocab_size()` kompatibel `get_vocab_size()/vocab_size/len`.
- Pretraining memakai `LlamaConfig`/`LlamaForCausalLM` + accelerate; full config 768/12/12/1408/vocab 16.384 = **79.842.048** parameter.
- SFT memakai `trl.SFTTrainer` + `completion_only_loss=True`; fallback dummy dihapus.
- Eval memakai HF model; BPB bits/byte.

## Smoke test
- Tiny HF model (2,130,240 params) 5 step; loss ~10.18.
- Eval tiny: BPB ~3.037 bits/byte, cloze 0.05 (model masih 5 step).
- SFT TRL sampai tokenisasi/build labels; CPU lokal OOM saat training (perlu GPU).

## M3/M5 — status 2026-12-30
- Refaktor lengkap: HF Llama 79.842.048 param, accelerate fp16/accum, checkpoint penuh (optimizer/scheduler/GradScaler/RNG/progress), upload HF 30–45 menit atau 500M token, resume lokal/HF, prune.
- TRL `SFTTrainer` + completion-only loss, checkpoint/resume, fail-loudly bila data kosong.
- Data: `shards.jsonl` per shard, resume append, tokenizer reuse.
- GitHub Actions: `ci.yml`, `kaggle-batch.yml` (manual dispatch), `kaggle-status.yml`; secret `KAGGLE_API_TOKEN` (token Kaggle `KGAT_`), plus `KAGGLE_USERNAME` bila perlu; creds HF dari `jekoor-creds`. `kaggle/run.py` mendownload repo publik ke `/kaggle/working/Jekoor` lalu menjalankan `scripts/run_kaggle.py`; workflow menulis stage/resume/extra ke konstanta run.py karena Kaggle hanya mengupload code_file.
- PR #9 merged dengan CI hijau; `main` dilindungi (wajib `ci`, no force/delete). Issue #1–#7 closed.
- Release `v0.1.0-smoke` dibuat (tag/Release) dengan metrik smoke dan catatan bahwa 2B belum dijalankan.
- SFT TRL: fix truncasi prompt agar completion-only label tidak ter-drop; smoke lokal 8 row Cendol, 2 step CPU, `SFT done` (loss 9.619 model tiny); PR #12 merged, CI hijau.
- Refactor naming/paths (#14): package umum → `src/`, folder kernel → `kaggle/`; output `/kaggle/working/outputs/{data,base,sft}`; semua import/path/workflow/README diperbarui.
- Data: `prepare_data.py` membuat/upload HF dataset `Jekoor/jekoor-80m-data-2b` (tokenizer/shards/manifest), dan memulihkan manifest/shards/tokenizer saat resume.
- Config: `Jekoor/jekoor-80m-{data,base,sft-2b,checkpoints}`; `src/sft.py` meneruskan `token=hf_token` ke `HfApi`.
- Workflow: `stage=data` CPU (`enable_gpu:false`, tanpa `--accelerator`); `smoke/train-2b/sft/eval` T4.
- Data/SFT: parquet shard reader (FineWeb2-HQ/Common Corpus/Cendol) menghindari streaming abort; `prepare_data` memakai `shards.jsonl`/manifest; SFT Cendol 5 row/2 step CPU OK.
- Full 80M smoke: 2 step CPU dengan config penuh (vocab 16384) OK, params `79842048`; data 2B belum dijalankan.
- `prepare_data` sekarang cek `repo_exists` sebelum restore; repo data belum ada -> start fresh, bukan error restore.
- PR #15 squash merge ke main `0a8716a`; CI hijau (2 jobs, ~50–59s). Rename/paths/data/SFT/workflow tersimpan; no old refs.
- PR #19: target HF org `Jekoor` (`jekoor-80m-{data,base,sft-2b,checkpoints}`), creds `hf.env`, docs identitas.
- Full 2B training + SFT + eval belum dijalankan; issue #8 tetap terbuka sebagai blokir kuota/waktu. Kaggle smoke v2/v3/v4 di-cancel oleh user; jangan double-run.

## 2026-12-30 — M4 audit / hardening (current)

- Re-audited configs/CLI/library behavior. Added explicit `configs/{data,smoke,train,sft,eval}.yaml`;
  `configs/train.yaml` now points to the full 80M config, fp16, batch 4/accum 2, and
  `src/train.py` uses accelerator gradient accumulation and prepared optimizer/scheduler.
- Fixed `src/train.py`: resume now loads model weights (not only optimizer state), rebuilds
  the sampler at the global offset instead of `skip_first_batches`, fails loudly when the
  resume offset exceeds the dataset, and saves `latest` with model/optimizer/scheduler/RNG.
  Fixed a hang when a resumed dataloader was exhausted (no more infinite loop).
- Fixed `scripts/prepare_data.py`: dedup counts accepted texts only; holds dedup index and
  holdout across resume; requires existing tokenizer on resume; refuses tokenizer changes on
  packed shards; uploads dedup/data card; final upload is fail-loud.
- Added `src/orchestrator.py`, `scripts/fetch_data.py`, `scripts/update_readme.py`, per-stage
  configs, and `.github/workflows/update-readme.yml`. Smoke plans use only
  `jekoor-80m-smoke-*` repos/outputs; data/train-2b/sft/eval use production targets.
- `scripts/run_kaggle.py` now dispatches one stage only; dry-runs for all five stages were
  inspected. Clean data runs do not pass `--resume-data/--skip-tokenizer`.
- `pyproject.toml`, `LICENSE`, `docs/decisions.md`, `docs/stages/*.md`, and a refreshed
  `README.md` were added. Root README uses managed status blocks; the workflow opens a PR
  (no direct push to protected `main`).
- Tests: `pytest -q` -> **11 passed**; `scripts/smoke_test.py` -> tiny 5->12 steps, loss
  4.9789 -> 4.2927, BPB ≈1.90, params 98,624, full params 79,842,048.
- `Jekoor/jekoor-80m-base-2b` and `Jekoor/jekoor-80m-checkpoints` were deleted smoke
  artifacts and verified absent. The old `Jekoor/jekoor-80m-data-2b` bundle was
  then deleted on request; the first data run auto-creates the same repo name.
  Full 2B/SFT/eval were not run and no fake production models were created.


## 2026-12-30 — Quota mixing / spillover / same-path resume (current)

- Added `src/mixing.py` (largest-remainder quotas, actual-source lookup,
  spillover plan with exhausted-source exclusion) and `src/mixed_sampler.py`
  (contiguous source groups from `shards.jsonl`, deterministic weighted fair
  queue, exact `start` skip for resume).
- `scripts/prepare_data.py` now uses per-source quotas and spillover; preserves
  old shards/records, skips sources with `actual_tokens >= quota`, records
  `quota`/`actual_tokens`/`overflow_tokens`/`actual_shares`, flushes/uploads
  every `--chunk-tokens`, and migrates a missing dedup index with a fresh index
  instead of failing. `--weights`, `--fill-shortfall`, and `--chunk-tokens`
  are exposed (orchestrator/`run_kaggle.py` forward config/CLI).
- `src/pack.py` tags shards with `source`, flushes per source, and returns the
  true added token count (including EOS); `src/train.py` uses the weighted
  sampler at `start_step * batch_size * grad_accum`.
- Wikidata SPARQL retries 500/429/5xx with exponential backoff before treating
  a page as exhausted; spillover handles residual shortfall.
- Tests: `pytest -q` -> **38 passed**, including quota 55/25/15/5 at 2B,
  spillover from an exhausted source, old-manifest resume without dedup index,
  sampler completeness/start-skip/DataLoader order, and source-tagged groups.
  `scripts/smoke_test.py` still passes (tiny 98,624 params, BPB ≈1.57; full
  79,842,048 params). Full 2B training/data build still not run.
