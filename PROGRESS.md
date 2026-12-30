# PROGRESS Jekoor 80M

## 2026-12-30 — M0 setup
- Read PLAN.md; cloned `Jekoor/Jekoor`.
- Token GitHub klasik bekerja (commit PLAN.md `94f8d42`).
- HF token lama valid (`aryasptn-a`).
- Kaggle GPU T4x2 terverifikasi (smoke kernel: torch 2.11+cu130, 2 devices).
- Disk lokal ~14 GB; venv CPU dibuat.

## M1 data — smoke
- Tokenizer BPE 32k dilatih; 66,2k token train; 549k token holdout (smoke kecil).
- MinHash/LSH + filter PII/toxicity/quality tersedia.
- Full pipeline belum menjalankan 2B; Common Corpus streaming OOM lokal; Kaggle perlu dicoba.
- Catatan: HPLT v3.0 tidak tersedia di HF; unduh dari situs resmi. Indo-Instruct-v1 tidak ditemukan.

## M2 smoke training
- Tiny model (2,130,240 params) 5 step; loss ~10.17; BPB holdout ~10.11 nats/token.
- Bug diperbaiki: indexing shard 2D, RoPE shape, BPB accumulator.
- Full model eksak: 102,451,968 (tied) / 127,027,968 (untied).

## M3/M5
- Full 2B training + SFT + eval belum selesai; perlu jalankan kernel Kaggle dan pantau.
