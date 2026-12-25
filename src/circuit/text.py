"""Qwen's text vocabulary as the weight-circuit paths see it.

Vendored from Qwenputer (MIT licence, see ``qwenputer/LICENSE``), originally
``chipformer/rv/bridge.py``.  Only the vocabulary-facing part is kept: the
RV32 machine's trace bookkeeping (parking, sessions, echoing) is not part of
NeuroFabric.

The bridge maps between Qwen's tokenizer and the byte-level alphabet the
circuits see, and exposes the tool-call delimiters the front circuit keys on.
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path


__all__ = ["Text", "text_token", "bytes_to_unicode", "default_tokenizer", "SPECIALS"]


# special tokens the firmware prints with putchar(256 + k)
SPECIALS = ["<tool_response>", "</tool_response>", "<think>", "</think>"]

# The P3 text bridge constants.  A call's text sits at TEXT_ADDR + TEXT_ROW * i,
# UTF-8 bytes NUL-padded to TEXT_ROW.
TEXT_ADDR, TEXT_ROW, TEXT_ROWS = 0x8000, 16, 128

# A Qwen text token in the circuit's token stream: TEXT_TOKEN | qwen_id
TEXT_TOKEN = 1 << 24


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte-level BPE alphabet: byte -> the character that stands for it."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
        + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class Text:
    """Qwen's vocabulary as the bridge sees it: each token's bytes, and the printable tokens."""

    def __init__(self, tokenizer_json: str | Path) -> None:
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(tokenizer_json))
        vocab = self.tok.get_vocab(with_added_tokens=True)
        self.n = max(vocab.values()) + 1
        dec = {c: b for b, c in bytes_to_unicode().items()}
        added = {a.content for a in self.tok.get_added_tokens_decoder().values()} \
            if hasattr(self.tok, "get_added_tokens_decoder") else set()
        self.bytes = [b""] * self.n
        for s, i in vocab.items():
            if s in added or not all(ch in dec for ch in s):
                self.bytes[i] = s.encode()
            else:
                self.bytes[i] = bytes(dec[ch] for ch in s)
        ids = {s: i for s, i in vocab.items()}
        self.TCO, self.TCC = ids["<tool_call>"], ids["</tool_call>"]
        u = bytes_to_unicode()
        self.printable = [ids[u[b]] for b in range(256)] + [ids[s] for s in SPECIALS]
        self.pindex = {q: p for p, q in enumerate(self.printable)}
        self.NL = self.printable[10]

    def printable_index(self, qid: int) -> int | None:
        return self.pindex.get(qid)

    def row_bytes(self, qid: int) -> bytes:
        """A token's text-buffer row: its first TEXT_ROW bytes, NUL-padded."""
        b = self.bytes[qid] if 0 <= qid < self.n else b""
        return b[:TEXT_ROW].ljust(TEXT_ROW, bytes(1))

    def encode(self, s: str) -> list[int]:
        return self.tok.encode(s, add_special_tokens=False).ids

    def decode_bytes(self, qids: list[int]) -> bytes:
        return b"".join(self.bytes[q] for q in qids)

    @cached_property
    def byte_token(self) -> dict[int, int]:
        return {b: q for q, b in enumerate(self.printable[:256])}


def default_tokenizer() -> Path:
    """A Qwen3.5 tokenizer.json from the local HF cache."""
    import glob
    import os

    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    for name in ("Qwen3.5-4B", "Qwen3.5-0.8B", "Qwen3.5-9B"):
        hits = sorted(glob.glob(str(hub / f"models--Qwen--{name}" / "snapshots" / "*" /
                                    "tokenizer.json")))
        if hits:
            return Path(hits[-1])
    raise FileNotFoundError("no Qwen3.5 tokenizer.json in the HF cache")


def text_token(qid: int) -> int:
    return TEXT_TOKEN | qid
