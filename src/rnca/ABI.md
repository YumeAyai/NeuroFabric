# RNCA Runtime ABI v1

runtime_abi.Session(rows, dimension, slots, cells, protected, query, limits)
owns committed FP64 state and an i32 object table on the current CUDA device.
A fresh session has no logical objects. Limits are 16 rows, 32 dimensions,
32 slots, 64 cells per slot, and 32 append-only physical directions.

add_direction(key, value) registers physical geometry for use by future
device ALLOCs. Its direction is projected away from the configured
protected read. Infeasible directions are rejected before registration.
Directions and their write payloads are immutable; FREE removes a logical
binding and does not erase the shared matrix. set_limits changes the
absolute L1 target, protected and collateral budgets for subsequent calls.

execute(source, input_bytes=b"", limit=10000) assembles on the host, uploads
input and starts one GPU machine invocation. Handles may be passed as encoded
bytes using the application's input protocol. The result contains status,
scalar output words, projection and execution counts. Status 0 means HALT.
1 is budget, 2 pending writes, 3 PC, 4 output capacity, 5 invalid circuit bit,
6 bank index, 7 contract, 8 nonfinite query, 9 pool capacity, 10 invalid
handle/empty recall, 11 type/bounds. Output after an error is diagnostic.
Earlier COMMITs survive errors. Calls are serialized per session.

snapshot() is explicit diagnostic readback. No committed state is read
back, regenerated or uploaded between executions. State is device-local
and lives until the session is released. There is no disk checkpoint ABI.
Legacy static objects remain supported by the separate non-session runner.
The ABI has no model dependency, model adapters or process sandbox.
