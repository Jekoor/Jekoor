# Jekoor 80M

Model bahasa Indonesia 102,451,968 parameter (tied embeddings), arsitektur decoder-only:
d_model 768, 12 layer, 12 head (64 dim/head), FFN 1792 SwiGLU, RoPE, RMSNorm, seq 2048, fp16.
Tanpa tie: 127,027,968 parameter.

## Pipeline

1. `scripts/prepare_data.py` — streaming FineWeb2-HQ (`ind_Latn`), Common Corpus (filter lisensi), HPLT v3.0 (unduh map/shard dari `data.hplt-project.org`), Wikidata (SPARQL, label `id`); filter PII/toxicity/quality; MinHash/LSH dedupe; pelatihan BPE; tokenisasi/packing uint16; manifest.
2. `jekoor_80m/train.py` — DDP/accelerate, fp16, AdamW/cosine, checkpoint+optimizer+manifest, auto-resume, upload HF.
3. `jekoor_80m/sft.py` — SFT data (Cendol v1/v2, Aya, Indonesian Conversations) dengan loss jawaban; simpan model/tokenizer.
4. `jekoor_80m/evaluate.py` — BPB, cloze, sampel generasi.

## Reproduksi (Kaggle T4x2)

`kaggle kernels push -p kernels/jekoor80m` lalu pantau status/log. Script kernel memasang requirements dan menjalankan:

```
python scripts/run_kaggle.py --target-tokens 2000000000 --max-steps -1
```

Untuk smoke cepat:

```
python scripts/run_kaggle.py --smoke
```

## Artefak

- Data/tokenizer: dataset HF (manifest + Data Card).
- Base 2B: model repo `jekoor-80m-base-2b`.
- SFT: `jekoor-80m-sft-2b`.
- Checkpoint: `jekoor-80m-checkpoints`.

## Status

Lihat `PROGRESS.md`. Catatan: HPLT v3.0 tidak di-host di HF; download dari situs resmi. Indo-Instruct-v1 tidak ditemukan di HF dengan nama tersebut.
