# Jekoor 80M — Rencana Data & Pelatihan

Status: draft untuk review; Q1–Q3 terkunci, Q4 masih terbuka (porsi final setelah probe), Q5 terkunci.
Model: bahasa Indonesia, teks umum (chat/pertanyaan), 80M parameter.
Target tahap 1: **2 miliar token**. Tahap berikutnya: 4B → 6B → 8B, dengan gate di setiap tonggak.

---

## 1. Keputusan terkunci

- Model **base dulu**, baru **SFT** di tonggak 2B/4B/6B/8B.
- Sumber inti (4): FineWeb2-HQ, HPLT v3.0, Common Corpus, Wikidata Dumps.
- Target tahap 1: **2B token** (setelah filter/dedup/tokenisasi).
- Model: Llama HF (768/12/12/1408/vocab 16.384) = **79.842.048 parameter** terikat; tanpa tied ≈104.4M. Catatan: ini pengganti arsitektur custom 102,451,968; FFN 1408 dipilih untuk target ~80M.
- **Vocab: kandidat 16k / 32k / 64k (48k opsional). 32k kandidat utama; final setelah benchmark 100–200M token, lalu 2B untuk dua teratas.**
- Repo kode: `Jekoor/Jekoor` (stub, diisi proyek ini). Artefak data/model di Hugging Face.
- Recipe training **belum dikunci**; ditentukan setelah smoke test + probe.

## 2. Model

| Item | Nilai |
|---|---|
| Arsitektur | HF `LlamaConfig`/`LlamaForCausalLM`: RoPE, RMSNorm, SwiGLU, tied embeddings |
| d_model / layer / head | 768 / 12 / 12 (64 dim per head) |
| FFN | 1408 SwiGLU (target ~80M; 1792 menghasilkan ~90,5M) |
| Vocab | 16.384 untuk full (kandidat 16k/32k/64k; final setelah benchmark) |
| Seq len / packing | 2048, packing tanpa padding |
| Embedding | bobot output di-tie |
| Parameter eksak | **79.842.048** (Llama, vocab 16.384, tied); FFN 1408. Vocab 32k/FFN 1792 akan lebih besar. |
| Presisi | **fp16** (T4 tidak punya bf16 native) |

Catatan: jumlah eksak harus diukur dengan bantuan konfigurasi model yang ada; jangan anggap 82M sebagai harga final.

## 3. Sumber inti & lisensi

| Sumber | Peran | Volume yang diketahui | Lisensi | Kewajiban/filter |
|---|---|---|---|---|
| **FineWeb2-HQ** (`ind_Latn`) | teks web berkualitas tinggi, primer | 8.911.149 dokumen / 133,6 GB parquet | ODC-By 1.0 + terms Common Crawl | dedupe, filter bahasa/PII; dokumentasikan versi |
| **HPLT v3.0** (bin/batch kualitas tinggi) | teks web terfilter, sekunder/primer | 256,15 GB (~176,11 juta dokumen); 142,1 miliar token (tokenizer Gemma-3) | CC0-1.0 (kartu `ind_Latn`) | **bukan di-host HF** (kartu HF kosong); unduh dari `data.hplt-project.org/three/sorted/ind_Latn.map`; bin 10–8 dulu, 7 bila perlu; metadata Turku register + MinHash cluster size; dedupe |
| **Common Corpus** (filtri bahasa Indonesia + lisensi permisif) | data terbuka luas, termasuk verbalisasi Wikidata | 1.023.361 dokumen / 1,66 miliar kata / **4,38 miliar token** | lisensi per dokumen (PD, CC0, MIT, Apache, CC BY, dll.) | filter `license` ke permisif; **kecualikan CC BY-SA** jika ingin bebas share-alike |
| **Wikidata Dumps** | fakta terstruktur → teks/Q&A | belum dihitung | CC0 untuk data terstruktur (main/Property/Lexeme/EntitySchema) | hanya namespace terstruktur; namespace lain CC BY-SA; verbalisasi + dedupe |

Catatan lisensi:
- Common Corpus punya lisensi per dokumen; tabel paper mencantumkan juga **CC BY-SA 74,8 miliar token** di totalnya. Filter per dokumen wajib bila tidak ingin kewajiban share-alike.
- FineWeb2-HQ dan mC4 tetap tunduk pada terms Common Crawl; hak konten tetap di pemilik situs.
- Wikidata: data terstruktur CC0, tetapi namespace non-terstruktur di dump bersifat CC BY-SA.
- GeoNames/1911 Britannica/MedlinePlus tidak masuk 4 inti; MedlinePlus hanya sebagian PD (A.D.A.M. dan ASHP berhak cipta), jadi tidak dipakai massal.

## 4. Pipeline data (tahap 1: 2B token)

1. **Sampling & verifikasi**
   - Ambil sampel per sumber; ukur jumlah dokumen/kata/token, rasio bahasa, duplikasi, dan kualitas.
   - HPLT v3.0 terverifikasi: 198 bahasa–script, ~30 triliun token total, 50 TB terkompres; `ind_Latn` 256,15 GB / 176,1 juta dokumen / 3,54 miliar segmen / 142,1 miliar token (tokenizer Gemma-3) / 610,5 miliar karakter.
   - Kriteria bin: mulai **bin 10–8**, perluas ke **7** bila target token belum tercapai. Gunakan metadata **Turku web register labels** (prioritaskan artikel informatif/naratif) dan **MinHash cluster size** bawaan.
2. **Pengumpulan/streaming** per sumber ke shard mentah + manifest (sumber, versi, lisensi, rentang, jumlah).
3. **Normalisasi & filter**
   - Unicode NFKC, normalisasi whitespace, buang boilerplate/cookie/navigasi.
   - Deteksi bahasa (GlotLID/fastText) + skrip Latin; buang non-Indonesia (kecuali yang dimaksudkan).
   - Kualitas: classifier berkualitas, panjang minimum, pengulangan, kadar simbol.
   - Toksisitas: filter (mis. model sej Celadon).
   - PII: Presidio + regex (NIK, nomor telepon/email, alamat); log yang dibuang.
4. **Deduplikasi gabungan**
   - Exact hash (SHA-256) dulu.
   - MinHash/LSH: 5-gram shingles, `num_perm` ~128, threshold ~0,72–0,80, bands/rows disesuaikan; dedupe **antar-sumber dan internal**.
   - Simpan cluster/minhash index agar resume konsisten; jangan dedupe ulang dengan parameter berbeda antar-sesi.
   - FineWeb2 menyimpan `minhash_cluster_size`; gunakan hanya bila jelas dimaksudkan (rehydration), bukan default untuk training.
5. **Tokenisasi**
   - BPE kandidat 16k/32k/64k (48k opsional), dilatih dari nol pada sampel Indonesia (plus sampel multilingua bila perlu); 32k kandidat utama.
   - Simpan vocab + merges + special tokens (`<pad>`, `<bos>`, `<eos>`, token chat nanti).
   - Tokenize ke shard uint16 + offsets + manifest; packing ke 2048.
   - Pisahkan **holdout** sejak awal (mis. 0,5–1%), jangan masuk training.
6. **QA data**
   - Hitung dokumen/kata/token per sumber dan total; verifikasi target 2B.
   - Cek duplikasi lintas sumber, rasio bahasa, kontaminasi holdout.
   - Terbitkan **data card**: sumber, versi, lisensi, filter, kriteria, hasil, batasan.
7. **Training tahap 1 (2B)**
   - Base model, fp16, DDP via `accelerate`, checkpoint + resume otomatis ke HF Hub.
   - AdamW, weight decay 0,1, β₂ 0,95, grad clip 1,0, warmup 1–2%, cosine ke ~10%.
   - Batch efektif ~262k token/step (8 × 2048 × accum 8 × 2 GPU); dikalikan ulang setelah ukur throughput.
   - LR kandidat: 3e-4 dan 6e-4; pilihan final lewat probe, bukan asumsi.
   - Evaluasi tiap 1B token dan di tonggak 2B; gunakan **BPB** (bits-per-byte) sebagai metrik utama, bukan perplexity per token.
   - Checkpoint tiap ~30–60 menit atau setiap 1B token (yang lebih dulu), plus versi terakhir; `/kaggle/working` tidak persisten.

## 5. Komposisi data (usulan awal, dapat diubah)

| Sumber | Porsi awal | Alasan |
|---|---:|---|
| FineWeb2-HQ | 55% | web Indonesia berkualitas tinggi, volume besar |
| Common Corpus (filter lisensi) | 25% | beragam domain, 4,38 miliar token Indonesia |
| HPLT v3.0 | 15% | data terfilter, lisensi CC0 |
| Wikidata (verbalisasi teks/Q&A) | 5% | pengayaan fakta, bukan pengganti prose |

Porsi ini **usulan**, bukan hasil ukur. Sesuaikan setelah probe kualitas dan kurva loss.

**Data SFT (terpilih):**
- **Cendol Collection v1**: 30.179.364 baris; 23 tugas/10 bahasa; **Apache-2.0**.
- **Cendol Collection v2**: general/human-centric; bagian dari ~50M instruksi; **Apache-2.0**.
- **Indo-Instruct-v1**: 488.910 contoh single-turn; **CC BY 4.0**; format `messages`; sebagian masih ada ketidaksempurnaan.
- **Aya Collection**: multibahasa; **Apache-2.0**; cek cakupan Indonesia.
- **Indonesian Conversation**: 1K–10K baris; **MIT**; kecil, untuk nada percakapan.
- Indo-Instruct-v1 tidak ditemukan di HF dengan nama tersebut; gunakan Cendol/Aya sebagai inti, dan dokumentasikan kegagalan akses. Hindari NusaDialogue (CC BY-SA 4.0) dan banyak dataset NusaCrowd NC/SA.
- Verifikasi lisensi per revision/file. Untuk 82M, kurasi/dedup/quality-filter dulu; 50M instruksi utuh tidak langsung dipakai.

## 6. SFT di tonggak

- Data instruksi/chat Indonesia (sumber terpilih di atas), format chat, loss hanya pada jawaban.
- LR jauh lebih kecil (mis. 1e-5–5e-5), 1–3 epoch, early stop pada validasi.
- Evaluasi: kualitas jawaban, kejujuran saat tidak tahu, respons toksik, sampel generasi.
- Bandingkan pra-training vs SFT agar efek fase terlihat.

## 7. Evaluasi & gate

- **BPB (bits-per-byte)** sebagai metrik utama; perplexity per token tidak komparabel antar vocab.
- Suite tugas kecil: QA faktual, ringkasan, transformasi/parafrase; opsional instruksi.
- Gate: **perplexity/BPB turun DAN minimal satu metrik tugas membaik, tanpa regresi besar**. Jika marginal/berhenti membaik di 8B → berhenti.
- Bandingkan antar-run dan pra-training vs SFT; catat versi model, data, dan recipe.

## 8. Komputasi & kuota

- Kaggle T4×2, ~30 jam GPU/minggu, sesi maksimal ~12 jam; kuota dicek sebelum run.
- Estimasi awal 2B: ±9–11 jam (asumsi efisiensi ~25–30% T4×2); **ganti dengan ukuran nyata** dari smoke test.
- Tanpa bf16; pakai fp16 + loss scaling.
- Checkpoint/resume deterministik; log path/step; verifikasi reload setelah resume.
- Tidak ada push/commit tanpa valid; token GitHub sudah terbukti bekerja untuk satu commit README.

## 9. Keamanan & tata kelola

- Manifest per shard: sumber, versi/commit, lisensi, filter, jumlah baris/token, hash.
- Hindari CC BY-SA bila tujuan rilis longgar; jika dipakai, dokumentasikan kewajiban.
- PII/toxicity: filter + pelaporan jumlah yang dibuang; jangan asumsikan bersih.
- Data card dan model card: sumber, versi, filter, batasan, cara mereproduksi.
- Catat semua keputusan filter agar bisa diulang/diubah tanpa mengulang pengumpulan.
- **Wikidata:** hanya entitas dengan label/deskripsi **Bahasa Indonesia (id)**; hindari membuang seluruh dump mentah agar model tidak menghafal fakta terlalu spesifik/noise.
  - Pre-training/annealing (teks faktual): gabungkan properti inti menjadi **1–3 kalimat natural per entitas**. Contoh: "Jakarta adalah ibu kota dan kota terbesar di Indonesia. Kota ini terletak di Pulau Jawa dan memiliki populasi ...".
  - SFT (Q&A): siapkan **3–5 variasi template pertanyaan** per properti populer (P31 jenis/kategori, P17 negara, P131 lokasi administratif, P569 tanggal lahir, P577 tanggal rilis, dll.).
  - Volume target: **20.000–50.000 entitas** paling relevan/lengkap; prioritaskan entitas dengan jumlah statement tinggi atau terkait Indonesia/knowledge umum.

## 10. Risiko utama

1. **HPLT v3.0**: versi/tag terverifikasi, tetapi definisi kriteria bin/kualitas dan pengelolaannya perlu disepakati.
2. **Deduplikasi lintas-sumber**: ambang MinHash terlalu tinggi/rendah bisa membuat duplikat lolos atau data terbuang; uji pada sampel.
3. **Lisensi Common Corpus**: 74,8 miliar token CC BY-SA di total; perlu filter per dokumen.
4. **Wikidata**: kualitas verbalisasi dan duplikasi fakta; volume belum dihitung.
5. **Kapasitas 80M**: chat/QA akan terbatas; jangan jadikan target kualitas produksi.
6. **Kuota/sesi**: 2B bisa butuh beberapa sesi; rencana resume wajib.
7. **Ketersediaan data**: kualitas > kuantitas; jangan skala sebelum kualitas terukur.

## 11. Milestone

- **M0 — setup:** env, token, repo, verifikasi sumber (HF/Kaggle/GitHub).
- **M1 — data 2B:** sampling, filter, dedupe, tokenisasi, manifest, holdout, data card.
- **M2 — smoke/probe:** overfit satu batch; ukur tok/s/VRAM; bandingkan 2–3 kandidat LR; kunci recipe.
- **M3 — training 2B + gate:** checkpoint/resume, eval tiap 1B, keputusan lanjut/berhenti, SFT di 2B.
- **M4 — skala:** 4B (dan seterusnya bila lulus), dengan pola yang sama; hentikan saat gate gagal.
- **M5 — evaluasi & rilis:** model card, data card, laporan eval, reproduksi.

## 12. Status pertanyaan

Q1–Q3 terkunci; Q4 masih terbuka (porsi final setelah probe); Q5 terkunci. Rincian di bagian 13.

## 13. Jawaban pertanyaan 1–5 (riset)

**Q1 — HPLT v3.0: tag & kriteria bin WDS.**
- Tag: `ind_Latn` di rilis HPLT Monolingual Datasets 3.0 (`HPLT/HPLT3.0` di Hugging Face).
- Volume sorted `ind_Latn`: **256,15 GB (~176,11 juta dokumen)**; packaging **CC0**.
- Bin WDS: HPLT mengurutkan dokumen global per bahasa by Web Docs Scorer (WDS), lalu shard per bin **10–5** (mis. `10_1.jsonl.zst`, `9_1.jsonl.zst`, …).
- Kriteria: mulai **bin 10–8**, perluas ke **7** bila target token belum tercapai. Gunakan metadata **Turku web register labels** (prioritaskan artikel informatif/naratif) dan **MinHash cluster size** bawaan.

**Q2 — sumber SFT final:** Cendol Collection v1 & v2; Indo-Instruct-v1; Aya Collection; Indonesian Conversation. (Cendol v1 30.179.364 baris, v2 bagian dari ~50M instruksi, keduanya Apache-2.0; Indo-Instruct-v1 488.910 single-turn, CC BY 4.0; Aya Apache-2.0, cek cakupan Indonesia; Indonesian Conversation 1K–10K, MIT. Hindari NusaDialogue CC BY-SA dan dataset NusaCrowd NC/SA; verifikasi per revision/file.)

**Q3 — skema verbalisasi Wikidata.**
- Filter hanya entitas dengan label/deskripsi **Bahasa Indonesia (id)**; hindari membuang seluruh dump mentah agar model tidak menghafal fakta terlalu spesifik/noise.
- Pre-training/annealing (teks faktual): gabungkan properti inti menjadi **1–3 kalimat natural per entitas**. Contoh: "Jakarta adalah ibu kota dan kota terbesar di Indonesia. Kota ini terletak di Pulau Jawa dan memiliki populasi ...".
- SFT (Q&A): **3–5 variasi template** per properti populer (P31 jenis/kategori, P17 negara, P131 lokasi administratif, P569 tanggal lahir, P577 tanggal rilis, dll.).
- Volume target: **20.000–50.000 entitas** paling relevan/lengkap; prioritaskan entitas dengan jumlah statement tinggi atau terkait Indonesia/knowledge umum.

**Q4 — porsi data & CC BY-SA.** Masih terbuka: porsi final setelah probe. Batas lisensi: kecualikan CC BY-SA/NC/tidak jelas. Kandidat porsi (A) 55/25/15/5; (B) 65/20/10/5; (C) 45/35/15/5; (D) 40/30/15/15. Gunakan metode pencampuran (RegMix/Data Mixing Laws/DoReMi/Aioli/Chameleon) dengan proxy pendek, 12–20 kombinasi, 3 seed, target BPB + downstream; validasi ulang di skala lebih besar. Jangan asumsi hasil proxy transfer otomatis ke 82M/2B.

**Q5 — vocab (locked).** Kandidat: 16k, 32k, 64k (48k opsional). 32k kandidat utama (BabyLM, TinyLlama); 16k jika parameter backbone harus besar; 64k jika data/komputasi menopang dan fertility menurun signifikan. **Jangan pilih sekarang.** Benchmark 100–200M token dulu, lalu 2B untuk dua teratas. Prioritas metrik: BPB + tugas downstream + efisiensi (token/word, waktu, memori), bukan perplexity per token. Catat: sebagian bukti dari model 20M/42M/100M/1,1B dan beberapa preprint; ekstrapolasi ke 82M perlu konfirmasi; Indonesian belum diuji di semua studi.

## 14. Refaktor stack (2026-12-30)

- **Data:** `datatrove==0.11` dipasang dan dipakai untuk pipeline reader/filter/writer bila tersedia; fallback `datasets` streaming + `datasketch` untuk exact/MinHash bila datatrove gagal/OOM. Manifest per shard tetap.
- **Tokenizer:** BPE Rust `tokenizers`, ekspor `PreTrainedTokenizerFast`; helper `vocab_size()` mendukung `get_vocab_size()/vocab_size/len(tok)`; SFT/eval memakai fast tokenizer.
- **Pretraining:** `LlamaConfig`/`LlamaForCausalLM` (RoPE, RMSNorm, SwiGLU, tied) + `accelerate` DDP/fp16/accumulation/GradScaler/checkpoint/HF. Config full: 768/12/12/1408/vocab 16.384 = **79.842.048** parameter.
- **SFT:** `trl.SFTTrainer` + `completion_only_loss=True`; fallback dummy dihapus dan dataset gagal -> `RuntimeError` keras.
- **Eval:** BPB kustom (bits/byte) + cloze + generasi; `lm-eval` tersedia untuk suite downstream bila kompatibel.
- **Dependensi:** `requirements.txt` lengkap (transformers, trl, datatrove, accelerate, datasets, tokenizers, safetensors, zstandard, lm-eval, dll.).
