# NeuroFabric

**A transformer whose partial weights are hand-built circuits.**

NeuroFabric is the complete research project behind the weight-circuit programme:
instead of asking an external calculator for the answer, the model itself gets
deterministic arithmetic circuits built from small `coef * a * relu(b)` units
(the same SwiGLU/FFN algebra used by the Qwen3.5 layers).  The tree holds the
local weight-circuit library, the general weight-circuit machine, the
control/data-flow split, and the verification material for each layer of the
stack.

This is the **release tree**: the deterministic circuit module and its
compiled artifacts, with no dependency on the upstream Qwenputer tree.  The
development-time tools for differential testing against the upstream RV32
baseline (`qwenputer/`, `src/compiler/`, `src/research/`, and the RV32
experiment scripts) are deliberately kept in the full development tree and
are not distributed here.

## What is in the box

| area | where | contents |
|---|---|---|
| **Model-side arithmetic (flagship)** | `src/qwen_front/` | Qwen3.5-0.8B text tower + **11 added arithmetic layers**; event-driven trigger on a tool-call token; `outputs/weights/front.safetensors` = the compiled incremental weights; `front.py` / `lane.py` install it into the model forward; dense and sparse/OpenGL executors |
| **Weight-circuit machine** | `src/rnca/` | RNCA / RASM v0.1: 26 exact i32 ALU ops lowered to FFN weight circuits; exact objects, generations, handles, FP64 continuous state, error contracts, `COMMIT` transactions; CPU, CUDA/Triton and Apple Metal backends; C→RASM compiler and shared IR |
| Exact-value runtime | `src/rnca/runtime_abi.py`, `metal/`, tests | persistent session ABI, dynamic object memory, recall, budgeted state updates, hardware-controller variants |
| Circuit library (local kernel) | `src/circuit/` | q35 IR (`Expr`, `Graph`, `FFN`, `Head`, `Target`, `evaluate`), exact primitives (`Circ`, `from_bits`, `thead`), emitters (`emit.py`), instruction-set-independent gadgets (`add_nibbles`, `counter`, `thermo`), the Qwen vocabulary bridge (`Text`), and the fused Triton executor (`Executor2`).  Vendored from Qwenputer (MIT) and stripped of RV32-specific logic. |
| Control / bounded graphs | `src/conditional/`, `src/machine/` | conditional execution kept on the compute side; expression → predicate DAG; reference and Torch backends |
| GPU compute paths | `src/gpu/` | OpenGL/Mesa compute paths and native C control (`fabric.py`, `bridge_gpu.py`) |
| Assets and fixtures | `work/` | tokenizer, Qwen base config/tokenizer, test fixtures (`split`, `loops`, `matrix`) |
| Design reports | `src/rnca/metal/RESULTS.md`, per-module READMEs | architecture, byte/state accounting and known limits |

## The idea, in one paragraph

A SwiGLU FFN unit computes `coef * a * relu(b)`.  If `a` and `b` are linear
forms of the residual stream, a whole Boolean circuit can be placed in a
handful of Qwen3.5 decoder layers — no training required.  NeuroFabric uses
that fact at two scales:

1. **Inside Qwen3.5-0.8B.** `qwen_front` adds 11 layers before the text tower.
   They recognise the `calc` tool-call template, align two decimal operands,
   compute `+`, `-`, `*` for 1–12 digit unsigned integers with bit/B​​CD
   circuits, and write the 98-bit result into a Gated DeltaNet state row.
   The original 24 layers and vocabulary projection stay untouched;
   `outputs/weights/front.safetensors` is the actual compiled weight delta.
2. **As a general machine.** `src/rnca` turns the same circuit algebra
   into an ISA of exact 32-bit operations and adds the capabilities needed by
   longer computations: exact objects, generations/handles, dynamic
   allocation, continuous FP64 state with error contracts, and atomic
   `COMMIT`/rollback.  CUDA (Triton), Apple Metal and CPU reference paths all
   execute the same weight-expression semantics; a C→RASM front-end and a
   shared CFG/SSA IR compile ordinary programs down to it.

## Verifications that accompany the code

- `outputs/artifacts/qwen_front/verification.json` (CPU) and
  `outputs/artifacts/qwen_front/verification_gl.json` (OpenGL): full-model checks of the
  11-layer front — arithmetic outputs, ordinary-text logits, token-level
  response equality and whole-block write-back.  The front README records
  `123456789012*987654321098 -> 121932631136585886175176` and 503 template
  cases (442 hits, 61 hand-backs).  These are records from the authoring
  machine; reproduce them only with the full model checkpoint and runtime
  dependencies described there.
- `src/rnca/README.md`, `metal/README.md`, `metal/RESULTS.md`,
  `RUNTIME.md`, `ISA.md`, `ABI.md`: the RNCA machine, semantics and measured
  results.  CUDA results were obtained on an NVIDIA GPU; the Metal backend was
  tested on Apple Silicon (15 acceptance tests, GCD end-to-end 5.34 ms; see
  `src/rnca/metal/RESULTS.md`).
- Unit/acceptance suites are in `src/rnca/test_*.py`,
  `src/rnca/metal/test_metal_backend.py`, `src/rnca/compiler/test_*.py`;
  `src/qwen_front/` contains its own checks.

## Quick entry points

```sh
# Model-side arithmetic: needs the Qwen3.5-0.8B checkpoint in work/qwen-base
# (config.json + tokenizer.json are here; place model.safetensors there too)
bash src/qwen_front/nf.sh --internal-only --read '123456789012*987654321098'

# The general RNCA weight-circuit machine (CPU smoke test)
python src/rnca/rasm.py src/rnca/fibonacci.rnca --device cpu
python src/rnca/rasm.py src/rnca/fibonacci.rnca --device mps --engine persistent
```

The scripts assume the project layout (`src/…`, `work/qwen-base`).  Python
dependencies (PyTorch, Transformers, NumPy, tokenizers, Triton) are not
vendored; see `requirements.txt` and the individual READMEs for what each path
needs.  The local `.venv`, experiment logs and old snapshot packages from the
authoring workspace are deliberately not part of this repository.

## Directory tree (short form)

```text
NeuroFabric/
├── README.md                        ← this file
├── src/                             ★ the toolkit: circuits, machine, control
│   ├── circuit/                     ★ local weight-circuit library (q35 IR, emit, gadgets, Text)
│   ├── qwen_front/                  ★ model arithmetic, 11-layer front
│   ├── rnca/                        ★ RASM machine + Metal + C→RASM + tests
│   ├── conditional/ · machine/      bounded-graph and control prototypes
│   └── gpu/                         OpenGL/Mesa compute paths, native C control
├── outputs/                         compiled artifacts and verification records
│   ├── weights/                     ★ compiled incremental weights (front/sparse .safetensors)
│   └── artifacts/                   verification data
│       ├── qwen_front/              ★ model-side check / bench / handoff records
│       └── calc_fast/               tool-call input fixtures used by src/conditional
├── work/                            Qwen3.5-0.8B config + tokenizer
├── LICENSE                          Apache License 2.0
├── requirements.txt                 Python dependencies (not vendored)
├── CHANGELOG.md                     what this tree contains and how it was verified
└── THIRD_PARTY_NOTICES.md           attribution and license scope
```

## Provenance and scope

The authorship history is in the per-topic reports.  This is the release tree:
the deterministic circuit module and its compiled artifacts, separated from the
development tree's upstream Qwenputer comparison and RV32 tooling.  The
Qwen3.5-0.8B base weights are not distributed here (only config/tokenizer and
the compiled NeuroFabric incremental weights are).

## Changelog

[CHANGELOG.md](CHANGELOG.md) lists what this tree contains — the front
arithmetic layers, the weight-circuit machine, the compilers — together with
the measured results and the artifacts that back each claim.

## License

NeuroFabric is licensed under the Apache License 2.0; see [LICENSE](LICENSE).

Code in `src/circuit/` is vendored from the upstream Qwenputer project (MIT,
Copyright (c) 2026 Divyansh Agrawal); the Qwen3.5-0.8B base weights are
governed by the Qwen license.  See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
for the full attribution.
