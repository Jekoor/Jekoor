import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.0):
        super().__init__()
        self.wi = nn.Linear(d_model, ffn_dim, bias=False)
        self.wg = nn.Linear(d_model, ffn_dim, bias=False)
        self.wo = nn.Linear(ffn_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        return self.wo(F.silu(self.wg(x)) * self.wi(x))

def _rope_tables(seq_len: int, head_dim: int, theta: float = 10000.0, device=None, dtype=torch.float32):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=dtype) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=dtype)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)

def apply_rope(x, cos, sin):
    # x: [B, H, T, D], cos/sin: [T, D/2]
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    cos = cos[None, None]  # [1, 1, T, D/2]
    sin = sin[None, None]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.stack([out1, out2], dim=-1).flatten(-2)

class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, rope_theta: float = 10000.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.rope_theta = rope_theta
    def forward(self, x, seq_len: int | None = None):
        b, t, d = x.shape
        seq_len = t
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        cos, sin = _rope_tables(seq_len, self.head_dim, self.rope_theta, device=x.device, dtype=x.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        y = y.transpose(1, 2).reshape(b, t, d)
        return self.out(self.dropout(y))

class Block(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, dropout=0.0, rope_theta=10000.0):
        super().__init__()
        self.n1 = RMSNorm(d_model)
        self.attn = Attention(d_model, n_heads, dropout, rope_theta)
        self.n2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, ffn_dim, dropout)
    def forward(self, x, seq_len):
        x = x + self.attn(self.n1(x), seq_len)
        x = x + self.mlp(self.n2(x))
        return x

class LM(nn.Module):
    def __init__(self, vocab_size, d_model=768, n_layers=12, n_heads=12, ffn_dim=1792,
                 seq_len=2048, rope_theta=10000.0, dropout=0.0, tie_embeddings=True):
        super().__init__()
        self.tie_embeddings = tie_embeddings
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, ffn_dim, dropout, rope_theta) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_embeddings:
            self.head.weight = self.embed.weight
        self.seq_len = seq_len
        self.apply(self._init)
    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
    def forward(self, input_ids, labels=None):
        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x, self.seq_len)
        x = self.norm(x)
        logits = self.head(x)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)
        return logits, loss
    def num_params(self):
        return sum(p.numel() for p in self.parameters())
    def generate(self, prompt_ids, max_new_tokens=64, temperature=0.8, top_p=0.95, greedy=False):
        self.eval()
        ids = prompt_ids.clone()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits, _ = self(ids[:, -self.seq_len:])
                next_logits = logits[:, -1, :] / max(temperature, 1e-6)
                if greedy:
                    next_id = next_logits.argmax(-1, keepdim=True)
                else:
                    sorted_logits, sorted_idx = torch.sort(next_logits, descending=True, dim=-1)
                    cumulative = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    mask = cumulative > top_p
                    mask[..., 1:] = mask[..., :-1].clone()
                    mask[..., 0] = False
                    next_logits = sorted_logits.masked_fill(mask, float("-inf"))
                    probs = F.softmax(next_logits, dim=-1)
                    next_id = torch.multinomial(probs, num_samples=1)
                ids = torch.cat([ids, next_id], dim=-1)
        return ids
