# Jekoor 80M

Model bahasa Indonesia **79.842.048 parameter** (HF Llama, tied embeddings): d_model 768, 12 layer, 12 head (64 dim/head), FFN 1408 SwiGLU, vocab 16.384, RoPE, RMSNorm, seq 2048, fp16.

## Stack

- Data: `datatrove` reader/filter/writer bila tersedia; fallback `datasets` streaming + `datasketch` (exact + MinHash/LSH). Manifest per shard.
- Tokenizer: BPE Rust `tokenizers`, diekspor ke `PreTrainedTokenizerFast`.
- Pretraining: `LlamaConfig`/`LlamaForCausalLM` + `accelerate` (DDP, fp16, grad accumulation, GradScaler, checkpoint/HF auto-resume).
- SFT: `trl.SFTTrainer` + `completion_only_loss=True`; gagal load data => error keras (tanpa dummy).
- Eval: BPB bits/byte kustom + cloze + generasi; `lm-eval` untuk suite downstream bila kompatibel.

## Pipeline

1. `scripts/prepare_data.py` — FineWeb2-HQ (`ind_Latn`), Common Corpus (filter lisensi), HPLT v3.0 (`data.hplt-project.org`), Wikidata (SPARQL label `id`); filter/dedupe/tokenize/pack uint16/manifest.
2. `jekoor_80m/train.py` — HF Llama + accelerate; checkpoint/optimizer/manifest; auto-resume; upload.
3. `jekoor_80m/sft.py` — Cendol v1/v2 (Apache-2.0), Aya, dsb.; SFTTrainer.
4. `scripts/evaluate.py` — BPB/cloze/samples.

## Reproduksi

Kaggle: `kaggle kernels push -p kernels/jekoor80m --accelerator NvidiaTeslaT4`; pantau status/log.
Locally/smoke: `python scripts/run_kaggle.py --smoke`.

## Artefak

Data/tokenizer HF; base `jekoor-80m-base-2b`; SFT `jekoor-80m-sft-2b`; checkpoints `jekoor-80m-checkpoints`.

## Status

Lihat `PROGRESS.md`. HPLT v3.0 bukan di-host HF; Indo-Instruct-v1 tidak ditemukan di HF dengan nama tersebut.
