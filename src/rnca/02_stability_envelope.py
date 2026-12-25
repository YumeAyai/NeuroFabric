"""Sampled RNCA stability envelope. NumPy CPU, with explicit BF16 rounding."""
import argparse
import itertools
import json
import numpy as np

BUDGETS = (1e-6, 1e-4, 1e-2)
DTYPES = ("fp64", "fp32", "fp16", "bf16")


def quantize(x, precision):
    if precision == "bf16":
        # Round-to-nearest-even BF16 storage, represented in FP32.
        bits = np.asarray(x, dtype=np.float32).view(np.uint32)
        return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)
    return x.astype({"fp64": np.float64, "fp32": np.float32,
                     "fp16": np.float16}[precision])


def relative(got, want):
    result = float(np.linalg.norm(got - want) / np.linalg.norm(want))
    return result if np.isfinite(result) else float("inf")


def run(d, load, shape, precision, width, seed):
    n = round(d * load)
    rng = np.random.default_rng(seed)
    if shape == "orthogonal" and n <= d:
        keys = np.linalg.qr(rng.standard_normal((d, n)))[0]
    elif isinstance(shape, float):
        left, _ = np.linalg.qr(rng.standard_normal((d, min(d, n))))
        right, _ = np.linalg.qr(rng.standard_normal((n, min(d, n))))
        keys = (left * np.geomspace(1, 1 / shape, min(d, n))) @ right.T
    else:
        keys = rng.standard_normal((d, n))
    keys /= np.linalg.norm(keys, axis=0)
    gram = keys.T @ keys
    np.fill_diagonal(gram, 0)
    inverse = np.linalg.pinv(keys)
    want = rng.standard_normal((2, n))
    exact_state = want @ inverse
    q = lambda x: quantize(x, precision).astype(np.float64)
    state = q(exact_state)
    stored_keys, stored_inverse = q(keys), q(inverse)
    initial_error = relative(state @ keys, want)
    structural_error = relative(exact_state @ keys, want)
    peak = initial_error
    condition = float(np.linalg.cond(keys))
    overlap = float(np.abs(gram).max())
    previous = 0
    merge_error = None
    updates = rng.standard_normal((10000, 2))
    order = np.concatenate([rng.permutation(n) for _ in range(10000 // n + 1)])
    for checkpoint in (100, 1000, 10000):
        for offset in range(previous, checkpoint, width):
            stop = min(offset + width, checkpoint)
            # No concurrent writes to the same object. Split at a repeat.
            pending = order[offset:stop]
            while pending.size:
                _, first = np.unique(pending, return_index=True)
                count = next((i for i in range(len(pending)) if i not in first), len(pending))
                slots = pending[:count]
                values = updates[stop-len(pending):stop-len(pending)+count].T
                change = q(q(values) - q(state @ stored_keys[:, slots]))
                merged = q(state + q(change @ stored_inverse[slots]))
                if merge_error is None and count > 1:
                    sequential = state.copy()
                    for slot, value in zip(slots, values.T):
                        residual = q(q(value) - q(sequential @ stored_keys[:, slot]))
                        sequential = q(sequential + q(np.outer(residual, stored_inverse[slot])))
                    merge_error = relative(merged @ keys, sequential @ keys)
                state = merged
                want[:, slots] = values
                pending = pending[count:]
        previous = checkpoint
        current = relative(state @ keys, want)
        peak = max(peak, current)
        yield dict(d=d, n=n, load=n/d, key_family=shape, seed=seed,
                   condition=condition,
                   max_key_overlap=overlap, precision=precision,
                   updates=checkpoint, requested_width=width, initial_error=initial_error,
                   structural_error=structural_error, read_error=current,
                   checkpoint_peak_error=peak, first_merge_error=merge_error,
                   budgets_passed=[b for b in BUDGETS if peak <= b])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=1)
    args = parser.parse_args()
    baseline = (32, 0.75, "random", "fp32", 4)
    axes = ((16, 32, 64, 128, 256), (.25, .5, .75, .9, 1, 1.5, 2),
            ("orthogonal", "random", 10., 100., 1000., 10000., 100000.),
            DTYPES, (1, 2, 4, 8, 16, 32))
    cases = dict.fromkeys(tuple(value if i == axis else base
                               for i, base in enumerate(baseline))
                          for axis, values in enumerate(axes) for value in values)
    cases.update(dict.fromkeys((32, load, condition, p, width)
        for load, condition, p, width in itertools.product(
            (.75, 1., 1.5), (100., 10000.), DTYPES, (1, 8, 32))))
    for seed, case in itertools.product(range(args.seeds), cases):
        with np.errstate(over="ignore", invalid="ignore"):
            for row in run(*case, seed):
                row["nonfinite_error"] = not np.isfinite(row["checkpoint_peak_error"])
                row = {key: None if isinstance(value, float) and not np.isfinite(value)
                       else value for key, value in row.items()}
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
