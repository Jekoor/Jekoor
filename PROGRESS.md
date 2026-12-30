# PROGRESS Jekoor 80M

## 2026-12-30 — M0 setup
- Read PLAN.md; cloned `Jekoor/Jekoor`.
- GitHub token klasik bekerja (commit PLAN.md `94f8d42`).
- HF token lama valid (`aryasptn-a`).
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

## M3/M5
- Full 2B training + SFT + eval belum selesai.
- Kaggle smoke v4 masih RUNNING/log kosong (bisa queue/instalasi); perlu perbaikan/pantau.
