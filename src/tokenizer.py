import json
import os
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors

def train_tokenizer(texts, vocab_size: int = 32000, out_dir: str = "tokenizer", special=None):
    os.makedirs(out_dir, exist_ok=True)
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=special or ["<unk>", "<pad>", "<bos>", "<eos>"], show_progress=False)
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<bos> $A <eos>",
        pair="<bos> $A <eos> <bos> $B <eos>",
        special_tokens=[(tok, tokenizer.token_to_id(tok)) for tok in ["<pad>", "<bos>", "<eos>"] if tokenizer.token_to_id(tok) is not None],
    )
    tokenizer.save(os.path.join(out_dir, "tokenizer.json"))
    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(tokenizer.get_vocab(), f, ensure_ascii=False, indent=2)
    return out_dir

def load_tokenizer(path: str):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(path)

def export_fast_tokenizer(path: str, out_dir: str):
    """Export tokenizers.Tokenizer to transformers PreTrainedTokenizerFast."""
    os.makedirs(out_dir, exist_ok=True)
    from transformers import PreTrainedTokenizerFast
    tok = Tokenizer.from_file(path)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>", pad_token="<pad>", bos_token="<bos>", eos_token="<eos>",
    )
    # Transformers 5.x backends sometimes drop special-token metadata on save/load;
    # restore explicitly (tokens exist in the BPE vocab).
    fast.pad_token = "<pad>"
    fast.eos_token = "<eos>"
    fast.bos_token = "<bos>"
    fast.unk_token = "<unk>"
    fast.save_pretrained(out_dir)
    return out_dir

def load_fast_tokenizer(path: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, use_fast=True)

def vocab_size(tok) -> int:
    """Cross-version helper: get_vocab_size() / vocab_size / len(tok)."""
    if hasattr(tok, "get_vocab_size"):
        try:
            return int(tok.get_vocab_size())
        except Exception:
            pass
    if hasattr(tok, "vocab_size"):
        return int(tok.vocab_size)
    return len(tok)
