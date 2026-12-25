"""Paired resident CPU/CUDA benchmarks with fused array and factor baselines."""
import json
from statistics import median
from time import perf_counter

import torch


def benchmark(device, seed):
    rng = torch.Generator(device='cpu').manual_seed(seed)
    def rand(*shape):
        return torch.randn(*shape, generator=rng).to(device)

    n, rank, features, batches = 1024, 32, 128, 64
    codes = rand(n, rank)
    state = rand(rank, features)
    array = codes @ state
    weights = rand(batches, n)
    query = rand(8, rank)
    indices = (query @ codes.T).topk(16).indices
    transition = rand(features, features) / features ** .5
    repeats = 12

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    def time(fn):
        for _ in range(3):
            fn()
        sync()
        timings = []
        for _ in range(repeats):
            start = perf_counter()
            result = fn()
            sync()
            timings.append(1000*(perf_counter()-start))
        return result, median(timings)

    def retrieval(data, encoded):
        ids = (query @ codes.T).topk(16).indices
        aggregate = data[ids].sum(dim=1)
        return aggregate @ state if encoded else aggregate

    def persistent(data):
        for _ in range(8):
            data = data @ transition
        return data

    tests = [
        ("weighted_queries", lambda: weights @ array, lambda: (weights @ codes) @ state,
         lambda: (weights @ codes) @ state),
        ("object_aggregate", lambda: array[indices].sum(dim=1),
         lambda: codes[indices].sum(dim=1) @ state,
         lambda: codes[indices].sum(dim=1) @ state),
        ("retrieval_and_compute", lambda: retrieval(array, False),
         lambda: retrieval(codes, True), lambda: retrieval(codes, True)),
        ("structured_storage_read", lambda: array[indices], lambda: codes[indices] @ state,
         lambda: codes[indices] @ state),
        ("persistent_transforms", lambda: persistent(array), lambda: codes @ persistent(state),
         lambda: codes @ persistent(state)),
    ]
    for task, dense, factor, representation in tests:
        expected, dense_ms = time(dense)
        factored, factor_ms = time(factor)
        represented, representation_ms = time(representation)
        torch.testing.assert_close(represented, factored)
        relative = ((represented-expected).norm()/expected.norm()).item()
        assert relative < 1e-5, (task, relative)
        # Retrieval requires the key array in every implementation.
        retrieval_bytes = codes.nbytes if task == "retrieval_and_compute" else 0
        print(json.dumps(dict(task=task,device=device,seed=seed,relative_error=relative,
            dense_ms=dense_ms,factor_ms=factor_ms,representation_ms=representation_ms,
            dense_resident_bytes=array.nbytes+retrieval_bytes,
            factor_resident_bytes=codes.nbytes+state.nbytes, factor_source="known synthetic rank",
            arithmetic="fp32", reads=indices.numel(), repeats=repeats)),flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        for device in ("cpu","cuda"):
            if device=="cpu" or torch.cuda.is_available():
                for seed in (13001,13002,13003):
                    benchmark(device,seed)
