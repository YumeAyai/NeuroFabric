# Changelog

All notable changes to NeuroFabric are recorded here.

NeuroFabric is a research project rather than a versioned software release, so
entries below are grouped by the milestone that introduced the capability.
The weights, machine semantics and measured results quoted here are the ones
stored in this repository; each entry points at the report or artifact that
backs it.

## 0.1.0 — 2026-12-25

First public tree of the consolidated weight-circuit project.  The repository
is released under the Apache License 2.0 (see [LICENSE](LICENSE)); attribution
for bundled third-party material is in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### Model-side arithmetic — `src/qwen_front/`

- 11 hand-built arithmetic layers added in front of the Qwen3.5-0.8B text
  tower.  The circuits are compiled into FFN weights directly, using the
  `coef * a * relu(b)` SwiGLU algebra; no training is involved.
- The compiled incremental weights are shipped as
  `outputs/weights/front.safetensors` (117 tensors, 27,355,906 dense layer
  parameters, 131,726 non-zero weights) and the sparse program table as
  `outputs/weights/sparse.safetensors`.
- Event-driven trigger on a `calc` tool-call token (ids 248058 / 248059);
  the model recognises the template, aligns two decimal operands, computes
  1–12 digit unsigned `+ - *` with bit/BCD circuitry, and writes the result
  into a Gated DeltaNet state row.
- `123456789012 * 987654321098` → `121932631136585886175176` (24 digits,
  77-bit result) verified end to end on the full model.
- Differential suite: 503 template cases (432 operation/width combinations),
  442 circuit hits, 61 hand-backs, 9,754 controlled predictions with zero
  differences; cross-chunk input, flow cancellation and session isolation also
  covered.  Records: `outputs/artifacts/qwen_front/cases.json`.
- Full-model acceptance: plain-text logits unchanged (max abs delta 0 over
  2,234,880 entries), the original `lm_head` stays in place, whole-block
  write-back verified, and generation continues correctly afterwards
  (`1/3` hands back to the tool, `7-12` → `-5`, `999999999999+1` →
  `1000000000000`).  Records: `outputs/artifacts/qwen_front/verification.json`
  and `verification_gl.json`.
- Sparse and dense executors: an OpenGL compute path with per-event
  scheduling, plus a fault-injection test proving a stale register cannot
  escape after a dropped store.  Records: `outputs/artifacts/qwen_front/`
  (`bench_gl.json`, `handoff.jsonl`, `stale.json`).

### Weight-circuit machine — `src/rnca/`

- RNCA / RASM v0.1: 26 exact i32 ALU operations (11 arithmetic/bitwise,
  `NOT`, `NEG`, `SELECT`, and signed/unsigned comparisons) lowered to FFN
  weight circuits.  Semantics are specified in `src/rnca/ISA.md`,
  `ABI.md` and `RUNTIME.md`.
- Exact objects with generations and handles, FP64 continuous state, error
  contracts and `COMMIT` transactions with rollback.
- Three backends: a CPU reference path, a CUDA/Triton path and an Apple Metal
  path.
- CUDA acceptance on an NVIDIA GPU (Python 3.13.15,
  PyTorch 2.11.0+cu128, Triton 3.6.0): 31 unit tests passed, no skips.  The
  regression does not need a model checkpoint.
- Metal acceptance on Apple Silicon (macOS, PyTorch 2.16.0): 15
  acceptance tests passed, zero skips, plus 512 random and boundary DIV/MOD
  inputs and 32 input-driven GCD cases matching the CPU reference value for
  value.
- Metal GCD optimisation: threadgroup width 32 → 128, then 16 SIMD lanes
  cooperating on each node's weight terms, then 256 / 512 threads brought the
  GCD warm median from 79.97 ms to 5.18 ms (ablation).  Measured end to end,
  including allocation, initialisation and readback, the same program went
  from 79.52 ms to 5.34 ms — about 14.9× — with the GPU event itself at
  3.92 ms.
  Circuit semantics are unchanged: weights, coefficients, ReLU and the
  `coef * a * relu(b)` expression are preserved, FP32 accumulation order is
  kept, and the output is still checked bit by bit.  Report:
  `src/rnca/metal/RESULTS.md`.

### Compiler — `src/rnca/compiler/`

- A shared CFG/SSA/dependency IR and a C→RASM front-end for the RNCA machine.

### Control and state prototypes — `src/conditional/`, `src/machine/`, `src/gpu/`

- Conditional evaluation kept on the compute side: generational numeric
  slots, conditional modulo, and keeping the old value on failure, with a
  software OpenGL differential test.
- An exploratory prototype from expressions to predicated DAGs with explicit
  barriers, a reference backend and a torch big-integer backend.
- GPU, C and RV control paths, including the RV32IM + Zba program set and its
  OpenGL executor.

### Upstream and dependencies

- The upstream Qwenputer tree is not redistributed.  `src/circuit/` is
  vendored from it (commit `0cab570`) under the MIT license; see
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- The Qwen3.5-0.8B base checkpoint is not redistributed.  `work/qwen-base/`
  carries only `config.json` and `tokenizer.json`; place the upstream
  `model.safetensors` there to run the model-side paths.
- Python dependencies are not vendored; see `requirements.txt`.

### Repository layout

- `src/` holds the toolkit (circuits, machine, compilers, backends).
- `outputs/weights/` holds the compiled incremental weights;
  `outputs/artifacts/` holds the verification, benchmark and handoff records.
- `work/` holds the base config and tokenizer plus test fixtures.
