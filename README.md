# Jekoor 80M

Model bahasa Indonesia **79.842.048 parameter** (HF Llama, tied embeddings): d_model 768, 12 layer, 12 head (64 dim/head), FFN 1408 SwiGLU, vocab 16.384, RoPE, RMSNorm, seq 2048, fp16.

## Stack

- Data: `datatrove` reader/filter/writer bila tersedia; fallback parquet shard reader + `datasketch` (exact + MinHash/LSH). Manifest per shard; upload/resume ke HF dataset `Jekoor/jekoor-80m-data-2b`.
- Tokenizer: BPE Rust `tokenizers`, diekspor ke `PreTrainedTokenizerFast`.
- Pretraining: `LlamaConfig`/`LlamaForCausalLM` + `accelerate` (DDP, fp16, grad accumulation, GradScaler, checkpoint/HF auto-resume).
- SFT: `trl.SFTTrainer` + `completion_only_loss=True`; gagal load data => error keras (tanpa dummy).
- Eval: BPB bits/byte kustom + cloze + generasi; `lm-eval` untuk suite downstream bila kompatibel.

## Pipeline

1. `scripts/prepare_data.py` — FineWeb2-HQ (`ind_Latn`), Common Corpus (filter lisensi), HPLT v3.0 (`data.hplt-project.org`), Wikidata (SPARQL label `id`); filter/dedupe/tokenize/pack uint16/manifest.
2. `src/train.py` — HF Llama + accelerate; checkpoint/optimizer/manifest; auto-resume; upload.
3. `src/sft.py` — Cendol v1/v2 (Apache-2.0), Aya, dsb.; SFTTrainer.
4. `scripts/evaluate.py` — BPB/cloze/samples.

## Reproduksi

Kaggle: `kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4`; pantau status/log.
Locally/smoke: `python scripts/run_kaggle.py --smoke`.

## Artefak

- Data/tokenizer HF `Jekoor/jekoor-80m-data-2b`; base `Jekoor/jekoor-80m-base-2b`; SFT `Jekoor/jekoor-80m-sft-2b`; checkpoints `Jekoor/jekoor-80m-checkpoints`.
- Identitas: GitHub `aryasep-a` (repo `Jekoor/Jekoor`); Kaggle `aryaseptiananggara` (kernel/dataset `jekoor-creds`); HF token dari `jekoor-creds` (`aryasptn-a`) dan admin org `Jekoor`, sehingga upload ke `Jekoor/...`.

## GitHub workflow / automasi

- Semua perubahan lewat branch (`feat/...`, `fix/...`, `refactor/...`, `ci/...`, `docs/...`) dan PR ke `main`; `main` protektif: wajib CI hijau (`ci`), no force push/delete.
- `.github/workflows/ci.yml`: compileall + smoke (tokenizer/pack/train/resume/eval + param count) + dry-run Kaggle.
- `.github/workflows/kaggle-batch.yml`: `workflow_dispatch` saja (tidak auto GPU) dengan input `stage` (`data|smoke|train-2b|sft|eval`), `resume`, `extra_args`; memakai secret `KAGGLE_API_TOKEN` (plus `KAGGLE_USERNAME` bila perlu), mem-validate Python/YAML, push kernel, dan menulis ringkasan + URL ke `$GITHUB_STEP_SUMMARY`.
- `.github/workflows/kaggle-status.yml`: cek status/keluaran kernel tanpa menahan runner.
- Kredensial HF: dataset private Kaggle `jekoor-creds` dimount ke `/kaggle/input/jekoor-creds/` (`hf.token` atau `hf.env`); helper `src/creds.py` membaca/menyet `HF_TOKEN` tanpa mencetak. Jangan commit token/`kaggle.json`.
- Checkpoint: `train.py` menyimpan model/optimizer/scheduler/GradScaler/RNG + `progress.json`, upload ke HF tiap 30–45 menit atau 500M token, dan resume dari local/HF; `sft.py` memakai checkpoint TRL + resume; `prepare_data.py` memakai `shards.jsonl`, upload tokenizer/shards/manifest ke HF, dan memulihkan manifest/progres saat resume.
- Output paths: data `/kaggle/working/outputs/data`, base `/kaggle/working/outputs/base`, SFT `/kaggle/working/outputs/sft`.
- First data run: if `Jekoor/jekoor-80m-data-2b` does not exist, `prepare_data` starts fresh instead of failing restore; it then creates/uploads the dataset.
- Workflow GPU: `stage=data` memakai CPU (`enable_gpu:false`, tanpa `--accelerator`); `smoke/train-2b/sft/eval` memakai T4 (`enable_gpu:true` + `--accelerator NvidiaTeslaT4`).
- Reproduksi Kaggle: workflow dispatch (data CPU, sisanya T4) atau `kaggle kernels push -p kaggle`; smoke: `python scripts/run_kaggle.py --smoke --dry-run`.

## Status / release

- `v0.1.0-smoke` (tag/Release): refactor + CI hijau, smoke BPB ~1.9021 bits/byte pada model tiny 5-step; parameter penuh 79,842,048.
- PR #9, #10, dan #15 merged; `main` dilindungi wajib check `ci`.
- PR #15 (`0a8716a`) memuat refaktor package/kaggle paths, HF dataset upload/resume, reader parquet, SFT Cendol parquet, dan workflow CPU/GPU; CI hijau.
- Full 2B training/SFT/eval belum dijalankan (kuota/waktu; issue #8). Tidak ada klaim model 2B di HF.

Lihat `PROGRESS.md`. HPLT v3.0 bukan di-host HF; Indo-Instruct-v1 tidak ditemukan di HF dengan nama tersebut.
