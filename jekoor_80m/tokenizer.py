import json, os
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors

def train_tokenizer(texts, vocab_size: int = 32000, out_dir: str = "tokenizer", special=None):
    os.makedirs(out_dir, exist_ok=True)
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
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
