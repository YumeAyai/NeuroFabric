"""The weight-circuit library: every arithmetic circuit in NeuroFabric is expressed here.

A "weight circuit" is a small graph of exact arithmetic that is compiled into
model weights instead of being trained.  The graph is built with the classes in
this package, evaluated exactly (FP32 accumulation with an exact-arithmetic
contract), and then emitted as BF16 weight tensors that a plain transformer can
run.

Layers of the stack
-------------------

``graph``
    The symbolic layer: ``Expr`` (an affine form over dimensions), ``Dim``,
    ``FFN`` and ``Graph``.  A graph node is a linear combination of other
    nodes' outputs; the graph is what the emitters consume.

``ir``
    The circuit IR: ``Target`` (head counts and width), ``Head``, ``Chan``,
    ``FFN`` and ``evaluate`` (the exact reference evaluation).  ``K``,
    ``A_REF``, ``A_BIT`` and ``REF_COLS`` are the numeric constants the IR's
    exactness argument depends on.

``prims``
    The circuit primitives: ``Circ`` (the builder that wraps a ``Graph``),
    ``from_bits``, ``onehot_bits``, ``onehot_int``, ``cat``, and the head
    primitives ``sel``, ``chan`` and ``thead``.

``emit``
    The weight emitter: turns a built circuit into BF16 tensors plus a layout
    description, and back.

``gadgets``
    Arithmetic gadgets that are not tied to any instruction set: a
    carry-lookahead nibble adder, a decimal-limb mapper, a counter head and a
    thermometer encoder.

``text``
    The Qwen vocabulary bridge: the byte-level alphabet, the tool-call
    delimiters and the printable-token table.

``dsl_lib``
    Exact integer identities built from ReGLU units (``step``, ``hat``).

``triton_exec``
    The CUDA/Triton executor: the same circuit, evaluated on the GPU as fused
    Triton kernels under one CUDA graph.  It mirrors ``ir.evaluate``.

Provenance
----------

The graph, IR, primitives and emitter come from the upstream Qwenputer project
(MIT licence, Copyright (c) 2026 Divyansh Agrawal); ``gadgets.py`` and
``text.py`` were extracted from its ``chipformer/rv`` package, which contained
no RV32-specific logic beyond its packaging.  ``THIRD_PARTY_NOTICES.md``
carries the full attribution.  The arithmetic is unchanged: circuits built with
this package stay bit-identical to the ones the shipped weights were compiled
from.
"""

from .graph import FFN, ONE, Expr, Graph, Num, as_expr
from .ir import Chan, Head, Target, evaluate
from .prims import Circ, cat, chan, from_bits, onehot_bits, onehot_int, sel, thead
from .gadgets import (
    add_nibbles,
    adder_stage2,
    bit_indices,
    counter,
    fn_bits,
    lits_of,
    stage1_digits,
    thermo,
)
from .text import SPECIALS, Text, bytes_to_unicode, default_tokenizer, text_token
from .dsl_lib import Circuit, MAX_POS


__all__ = [
    # graph
    "Expr", "Graph", "Num", "FFN", "ONE", "as_expr",
    # ir
    "Target", "Head", "Chan", "evaluate",
    # primitives
    "Circ", "from_bits", "onehot_bits", "onehot_int", "cat", "sel", "chan", "thead",
    # gadgets
    "add_nibbles", "adder_stage2", "stage1_digits", "fn_bits", "bit_indices",
    "lits_of", "counter", "thermo",
    # text bridge
    "Text", "text_token", "bytes_to_unicode", "default_tokenizer", "SPECIALS",
    # dsl library
    "Circuit", "MAX_POS",
]
