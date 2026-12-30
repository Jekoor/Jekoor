"""HF Llama construction/parity helpers.

Uses transformers LlamaConfig/LlamaForCausalLM so the model is compatible with
HF, vLLM, TRL and lm-evaluation-harness. RoPE + RMSNorm + SwiGLU + tied embeddings.
"""
import torch
from transformers import LlamaConfig, LlamaForCausalLM


def build_config(model_cfg: dict, vocab_size: int) -> LlamaConfig:
    if hasattr(model_cfg, "to_dict"):
        model_cfg = model_cfg.to_dict()
    return LlamaConfig(
        vocab_size=int(vocab_size),
        hidden_size=int(model_cfg.get("d_model", 768)),
        intermediate_size=int(model_cfg.get("ffn_dim", 1408)),
        num_hidden_layers=int(model_cfg.get("n_layers", 12)),
        num_attention_heads=int(model_cfg.get("n_heads", 12)),
        num_key_value_heads=int(model_cfg.get("n_kv_heads", model_cfg.get("n_heads", 12))),
        max_position_embeddings=int(model_cfg.get("seq_len", 2048)),
        rope_theta=float(model_cfg.get("rope_theta", 10000.0)),
        rms_norm_eps=float(model_cfg.get("rms_norm_eps", 1e-5)),
        tie_word_embeddings=bool(model_cfg.get("tie_embeddings", True)),
    )


def build_model(model_cfg, vocab_size: int):
    cfg = model_cfg if isinstance(model_cfg, LlamaConfig) else build_config(model_cfg, vocab_size)
    return LlamaForCausalLM(cfg)


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
