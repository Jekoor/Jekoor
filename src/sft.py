"""SFT with TRL SFTTrainer (completion-only loss), no silent dummy fallback."""
import os, json
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer, SFTConfig


def load_sft_rows(max_samples=2000, tokenizer=None, max_seq_len=1024):
    """Load Cendol v1 from parquet shards (no streaming thread; fails loudly if empty)."""
    import os
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    repo = "indonlp/cendol_collection_v1"
    files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset")
             if f.startswith("data/") and f.endswith(".parquet")]
    if not files:
        raise RuntimeError("Cendol SFT dataset has no parquet shards")
    rows = []
    for rel in sorted(files):
        path = None
        try:
            path = hf_hub_download(repo, rel, repo_type="dataset")
            pf = pq.ParquetFile(path)
            cols = [c for c in ["instruction", "input", "output", "prompt", "completion"]
                    if c in pf.schema_arrow.names]
            for batch in pf.iter_batches(batch_size=1000, columns=cols):
                for r in batch.to_pylist():
                    instruction = r.get("instruction") or r.get("prompt") or ""
                    inp = r.get("input") or ""
                    output = r.get("output") or r.get("completion") or ""
                    if not output:
                        continue
                    prompt = (instruction + "\n" + inp).strip()
                    if tokenizer is not None:
                        comp_ids = tokenizer(output, add_special_tokens=False).input_ids
                        budget = max_seq_len - len(comp_ids) - 8
                        if budget < 16:
                            continue
                        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
                        if len(prompt_ids) > budget:
                            prompt_ids = prompt_ids[:budget]
                            prompt = tokenizer.decode(prompt_ids, skip_special_tokens=False)
                    rows.append({"prompt": prompt, "completion": output.strip()})
                    if len(rows) >= max_samples:
                        return rows
        except Exception as e:
            print(f"Cendol parquet {rel} failed: {e}", flush=True)
        finally:
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
    if not rows:
        raise RuntimeError("Cendol SFT dataset loaded zero usable rows; refusing silent fallback")
    return rows


def sft(config, base_model, output_dir, hf_repo=None, max_samples=2000, max_steps=-1, resume=False, hf_token=None):
    cfg = config.get("sft", {})
    if hf_repo is None:
        hf_repo = cfg.get("hf_repo")
    tok = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    from .tokenizer import vocab_size as _vs
    _vocab = _vs(tok)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = load_sft_rows(max_samples, tokenizer=tok, max_seq_len=int(cfg.get("max_seq_len", 1024)))
    ds = Dataset.from_list(rows)
    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    args = SFTConfig(
        output_dir=output_dir,
        max_length=int(cfg.get("max_seq_len", 1024)),
        per_device_train_batch_size=int(cfg.get("batch_size", 2)),
        gradient_accumulation_steps=int(cfg.get("grad_accum", 4)),
        learning_rate=float(cfg.get("lr", 5e-5)),
        num_train_epochs=float(cfg.get("epochs", 1)),
        max_steps=int(max_steps) if max_steps and max_steps > 0 else -1,
        weight_decay=float(cfg.get("weight_decay", 0.01)),
        fp16=bool(cfg.get("fp16", True) and torch.cuda.is_available()),
        bf16=False,
        logging_steps=10,
        save_strategy="steps",
        save_steps=int(cfg.get("save_steps", 100)),
        save_total_limit=int(cfg.get("save_total_limit", 2)),
        report_to=[],
        completion_only_loss=True,
        packing=False,
    )
    resume_ckpt = None
    if resume and output_dir:
        ckpts = sorted([c for c in __import__("glob").glob(os.path.join(output_dir, "checkpoint-*")) if os.path.isdir(c)],
                       key=lambda p: int(p.rsplit("-", 1)[-1]))
        if ckpts:
            resume_ckpt = ckpts[-1]
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tok)
    trainer.train(resume_from_checkpoint=resume_ckpt)
    trainer.save_model(output_dir)
    tok.save_pretrained(output_dir)
    if hf_repo:
        try:
            from huggingface_hub import HfApi
            token = hf_token or os.environ.get("HF_TOKEN")
            api = HfApi(token=token)
            api.create_repo(hf_repo, repo_type="model", exist_ok=True)
            api.upload_folder(folder_path=output_dir, repo_id=hf_repo, commit_message="SFT checkpoint",
                              allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model"])
        except Exception as e:
            raise RuntimeError(f"HF upload to {hf_repo} failed: {e}") from e
    print("SFT done", flush=True)
