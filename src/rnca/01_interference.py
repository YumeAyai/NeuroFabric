"""Deterministic RNCA experiments for the simplified, ungated DeltaNet update."""
import json
import numpy as np


def write(state, key, value, direction=None):
    direction = key if direction is None else direction
    return state + np.outer(value - state @ key, direction)


def error(value, expected):
    return float(np.linalg.norm(value - expected))


def keys(rng, dimension, count):
    matrix = rng.standard_normal((dimension, count))
    return matrix / np.linalg.norm(matrix, axis=0)


def main():
    rng = np.random.default_rng(42)
    dimension = 16
    state = rng.standard_normal((4, dimension))
    value = rng.standard_normal(4)
    orthogonal, _ = np.linalg.qr(keys(rng, dimension, dimension))
    key, query = orthogonal[:, 0], orthogonal[:, 1]
    orthogonal_error = error(write(state, key, value) @ query, state @ query)
    query = (key + query) / np.sqrt(2)
    observed = (write(state, key, value) - state) @ query
    predicted = (value - state @ key) * (key @ query)
    formula_error = error(observed, predicted)

    basis = keys(rng, dimension, 8)
    dual = np.linalg.pinv(basis).T
    updated = write(state, basis[:, 0], value, dual[:, 0])
    protection = error(updated @ basis[:, 1:], state @ basis[:, 1:])
    target = error(updated @ basis[:, 0], value)

    capacity = []
    for count in (8, 16, 24, 32):
        trials = []
        for _ in range(32):
            basis = keys(rng, dimension, count)
            ram = rng.standard_normal((4, count))
            delta = np.zeros_like(state)
            for key, column in zip(basis.T, ram.T):
                delta = write(delta, key, column)
            fitted = ram @ np.linalg.pinv(basis)
            trials.append((error(delta @ basis, ram) / np.linalg.norm(ram),
                           error(fitted @ basis, ram) / np.linalg.norm(ram),
                           np.linalg.cond(basis)))
        delta, fitted, condition = np.median(trials, axis=0)
        capacity.append(dict(objects=count, ram_error=0, deltanet_error=delta,
                             least_squares_error=fitted, condition=condition))

    basis = keys(rng, dimension, 8)
    dual = np.linalg.pinv(basis).T
    initial = rng.standard_normal(state.shape)
    updates = rng.standard_normal((1000, 4))
    accumulated = {}
    for dtype in (np.float64, np.float32, np.float16):
        delta = initial.astype(dtype)
        exact = initial @ basis
        for index, column in enumerate(updates):
            slot = index % basis.shape[1]
            delta = write(delta, basis[:, slot].astype(dtype), column.astype(dtype),
                          dual[:, slot].astype(dtype))
            exact[:, slot] = column
        accumulated[np.dtype(dtype).name] = error(delta.astype(float) @ basis, exact)

    first, second = rng.standard_normal((2, 4))
    sequential = write(write(state, basis[:, 0], first, dual[:, 0]),
                       basis[:, 1], second, dual[:, 1])
    merged = state + (np.column_stack((first, second)) - state @ basis[:, :2]) @ dual[:, :2].T
    overlapping = write(write(state, basis[:, 0], first), basis[:, 1], second)
    reversed_order = write(write(state, basis[:, 1], second), basis[:, 0], first)
    merge_error = error(merged, sequential)

    weights = rng.standard_normal(basis.shape[1])
    readout = state @ (basis @ weights)
    decoded = (state @ basis) @ weights
    direct_error = error(readout, decoded)

    assert max(orthogonal_error, formula_error, protection, target, merge_error,
               direct_error) < 1e-10
    assert np.linalg.norm(observed) > 1e-3
    assert capacity[-1]["least_squares_error"] > 0.1
    print(json.dumps(dict(orthogonal_error=orthogonal_error, formula_error=formula_error,
                          observed_nonorthogonal_drift=float(np.linalg.norm(observed)),
                          dual_old_read_error=protection, dual_target_error=target,
                          capacity=capacity, repeated_update_error=accumulated,
                          merged_vs_sequential_error=merge_error,
                          overlapping_order_error=error(overlapping, reversed_order),
                          direct_vs_decoded_error=direct_error), indent=2))


if __name__ == "__main__":
    main()
