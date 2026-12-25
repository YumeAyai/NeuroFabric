# RASM v0.1 core

Exact words are signed i32. ADD, SUB, MUL and NEG wrap modulo 2^32.
DIV truncates toward zero and MOD follows the dividend sign. A zero
divisor yields -1 for DIV and the dividend for MOD. INT_MIN / -1 wraps.
Shift counts use the low five bits. SHR zero-fills; SAR extends the sign.
CMP returns 0 or 1; CMP.U* compares unsigned words. SELECT and BR treat
nonzero as true. The integer persistent backend executes the ALU using
compiled SwiGLU weight circuits.

READ and WRITE name legacy static objects. The dynamic profile uses
ALLOC, FREE, LOAD and STORE. A positive i32 handle encodes a generation
and a slot in its low eight bits. Handles are session-scoped. ALLOC kind
1 takes a cell count; kind 2 takes a physical direction index, or -1
for the first available direction. RUPDATE and RPROJECT operate on a
bound object; RRECALL returns a live binding selected by dot product.

Descriptor changes are visible inside a transaction. Payload reads use
committed data; new exact objects read as zero. COMMIT publishes exact,
continuous and descriptor changes. A fault discards unpublished changes,
retaining earlier commits. IN consumes preloaded bytes and returns -1 at
EOF. HALT rejects pending mutations.
