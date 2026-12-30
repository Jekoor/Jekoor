"""SFT with TRL SFTTrainer (completion-only loss), no silent dummy fallback."""
import os, json
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer, SFTConfig


def load_sft_rows(max_samples=2000, tokenizer=None, max_seq_len=1024):
    from datasets import load_dataset
    rows = []
    try:
        ds = load_dataset("indonlp/cendol_collection_v1", split="train", streaming=True)
        for r in ds:
            instruction = r.get("instruction") or r.get("input") or ""
            inp = r.get("input") or ""
            output = r.get("output") or ""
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
                break
    except Exception as e:
        raise RuntimeError(f"failed to load Cendol SFT data: {e}") from e
    if not rows:
        raise RuntimeError("Cendol SFT dataset loaded zero usable rows; refusing silent fallback")
    return rows


def sft(config, base_model, output_dir, hf_repo=None, max_samples=2000, max_steps=-1, resume=False):
    cfg = config.get("sft", {})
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
            HfApi().create_repo(hf_repo, repo_type="model", exist_ok=True)
            HfApi().upload_folder(folder_path=output_dir, repo_id=hf_repo, commit_message="SFT checkpoint",
                                 allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model"])
        except Exception as e:
            print("HF upload failed:", e, flush=True)
    print("SFT done", flush=True)
