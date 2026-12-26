# Jekoor

Logic AI/model bahasa Indonesia: arsitektur transformer, training loop
(pretrain/SFT, resumable), inference/generation, eval, dan config per ukuran.
Repo ini untuk **logic**, bukan artifact weight/checkpoint.

## Pembagian peran

- 🧱 Pipeline/data + tokenizer + tokenization: `Jekoor/jekoor-pipeline` (GitHub).
- 🤖 Tokenizer center: HF `Jekoor/jekoor-tokenizer` (private, revision terpin).
- 🧠 Model logic: repo ini (`Jekoor/Jekoor`).
- 🚀 Release HF model nanti: `jekoor-[parameter]-[version]` (mis.
  `jekoor-160m-v0.1`), gaya nama seperti SmolLM/Qwen. Belum dibuat.

## Status

- ⏸ Training model menyusul setelah corpus clean + tokenizer center final/freeze.
- 🔄 Pipeline corpus/tokenizer: `Jekoor/jekoor-pipeline` (fase aktif).
- 🧹 `jekoor-models` dihapus; logic model dipustakan di repo ini.
- Belum ada weight, checkpoint, atau HF model family.

## Langkah

1. Selesaikan koleksi corpus clean + latih/freeze tokenizer center (pipeline).
2. Scaffold logic model di repo ini (arsitektur + training loop minimal, real,
   tanpa weight) setelah corpus + tokenizer final.
3. Training/eval kecil, lalu release HF dengan naming `jekoor-[parameter]-[version]`.