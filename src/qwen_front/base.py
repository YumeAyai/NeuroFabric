"""Pretrained Qwen3.5 text-tower loader (shared by the front arithmetic circuit).

Loads only the unmodified pretrained text stack; never edits the source
checkpoint.  The compiled front arithmetic weights are installed separately by
FrontQwen.install().
"""
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

from lane import HERE

BASE = HERE.parents[1] / "work/qwen-base"


def load(base=BASE, head=None, device="cpu", install=True, model_cls=None):
    """Load only the pretrained text tower. Never edit the source checkpoint."""
    base = Path(base)
    cfg = Qwen3_5TextConfig(**json.loads((base / "config.json").read_text())["text_config"])
    if head is not None:
        with safe_open(head, "pt") as f:
            desc = json.loads(f.metadata()["layout"])
        if hashlib.sha256((base / "tokenizer.json").read_bytes()).hexdigest() != desc["tokenizer_sha256"]:
            raise ValueError("recompile the weights for this tokenizer")
    with torch.device("meta"):
        model = model_cls(cfg)
    prefix = "model.language_model."
    sd = {}
    for file in sorted(base.glob("*.safetensors")):
        with safe_open(file, "pt") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    sd["model." + k[len(prefix):]] = f.get_tensor(k)
    if not cfg.tie_word_embeddings:
        raise ValueError("this loader expects tied text embeddings")
    sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    model.load_state_dict(sd, strict=True, assign=True)
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(cfg)
    model.lm_head.weight = model.model.embed_tokens.weight
    model.requires_grad_(False)
    dtype = torch.float32 if str(device) == "cpu" else torch.bfloat16
    model.to(device=device, dtype=dtype).eval()
    if install:
        model.install()
    return model
