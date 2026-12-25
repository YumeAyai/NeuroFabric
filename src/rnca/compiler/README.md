# C to RASM compiler (prototype)

`c2rasm.py` translates a deliberately small C subset directly from Clang's JSON AST into RNCA RASM. It does not emit RISC-V assembly, object files, or ELF, and does not route through the old RV trace splitter.

```sh
python3 src/rnca/compiler/c2rasm.py input.c -o input.rnca --graph input.graph.json
python3 src/rnca/rasm.py input.rnca
PYTORCH_ENABLE_MPS_FALLBACK=0 python3 src/rnca/rasm.py input.rnca --device mps --engine persistent
```

## Supported in this prototype

- `main` with scalar signed 32-bit `int` locals
- integer literals, assignment, arithmetic/bitwise operators, comparisons, `++`/`--`
- `if`/`else`, `while`, `do`/`while`, `for`, `break`, `continue`, and `return`
- RASM `ADD`, `SUB`, `MUL`, `DIV`, `MOD`, bitwise operations, shifts, `CMP.*`, `SELECT`, branch and output instructions

Pointers, arrays, structs, floating point, unsigned and non-32-bit integers, function calls, initialized globals, and C shadowing are outside this first slice. Logical operators and `?:` require side-effect-free operands because this prototype lowers them eagerly rather than implementing C's conditional evaluation. Clang may accept a larger program than this backend can lower; unsupported AST nodes fail with a compiler diagnostic.

The optional graph JSON contains emitted RASM value nodes, def-use edges, and a backward control/compute classification. RASM retains source execution order and branch semantics; this classification is metadata for future circuit scheduling, not a claim that operations have already been moved or fused. Loop-carried writes to a scalar used in a predicate are included in the control closure.

## Branch lowering and the shared IR

An `if`/`else` diamond that assigns locals is lowered through an exact shadow
object (`@phi_vN`): both arms `WRITE` the value they would have produced,
`JMP` to the join, and the join `COMMIT`s and `READ`s the merged local. The
join is therefore represented in `ir.py` by state/dependency edges
(`WRITE` -> `COMMIT` -> `READ`), not by SSA phi nodes. SSA `PHI` records are
still emitted for hand-written RASM in which a register has several reaching
definitions at a join (`test_unified_compiler.py:test_ssa_join_exposes_phi`).
`compiler/examples/branch_equiv.rnca` is the checked-in RASM expansion of
`examples/branch.c`; the test compares its IR with the C frontend's IR.
The CUDA diamond-speculation path recognises these two pure ALU arms with
parallel `WRITE`s and merges the written values with a circuit `SELECT`.
The current CPU/Mac checks cover the lowering and MPS execution; the CUDA
speculation path needs a CUDA device to re-run.

## GPU frontend slice

On Apple Silicon, `--frontend mps` sends the C source buffer to a Metal shader. The shader validates a minimal `int main(){ int local = expression; return expression; }` form (up to eight local scalars), tokenizes and parses integer literals with parentheses and `+ - * / % ^`, applies precedence, and writes lowered instruction records on MPS. The wrapper serializes those records as RASM on the host.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/rnca/compiler/c2rasm.py input.c --frontend mps -o input.rnca
PYTORCH_ENABLE_MPS_FALLBACK=0 python src/rnca/rasm.py input.rnca --device mps --engine persistent
```

This GPU path supports up to eight initialized scalar locals (names up to 16 characters) and a single return expression, plus a pure `if (condition) return value; else return value;` form that lowers to one RASM `SELECT` circuit. It does not yet compile later assignments, branches, loops, or full C types. RASM parsing/circuit packing still use host preprocessing before device execution. The CPU Clang path remains available for the broader prototype subset.

## Control and XOR mapping

C `^` lowers to RASM `XOR`, whose value is computed by the RNCA weight circuit. `JMP` and `BR` update the device PC; they do not themselves invoke XOR. Equality comparison in the RASM ALU uses the XOR circuit internally. The CUDA backend has an optional diamond speculation path that computes eligible pure arms and merges them with circuit `SELECT`. The GPU C frontend now handles a simple pure return diamond by lowering both candidate values and the predicate into one RASM `SELECT`, so MPS executes both candidates in one weight-circuit step without a BR/JMP. MPS Metal's general BR/JMP runtime remains single-path; CUDA's generic diamond speculation is a separate path.
