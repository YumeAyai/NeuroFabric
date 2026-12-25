"""Real CUDA end-to-end comparison; never infer speed from block/launch counts."""
import argparse
import json
from pathlib import Path
import statistics
from time import perf_counter
import torch
from rasm import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('program', type=Path)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--limit', type=int, default=10000)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('a real CUDA device is required')
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    source = args.program.read_text()
    incoming = args.input.read_bytes() if args.input else b''
    expected = run(source, limit=args.limit, input_bytes=incoming)
    rows = {}
    for engine in ('legacy', 'fused', 'persistent'):
        metrics = {}
        def once():
            torch.cuda.synchronize()
            start = perf_counter()
            got = run(source, 'cuda', limit=args.limit, input_bytes=incoming,
                      engine=engine, metrics=metrics)
            torch.cuda.synchronize()
            elapsed = (perf_counter() - start) * 1000
            if got != expected:
                raise AssertionError((engine, got, expected))
            return elapsed
        first = once()
        for _ in range(3):
            metrics.clear()
            once()
        times = []
        for _ in range(args.repeats):
            metrics.clear()
            times.append(once())
        rows[engine] = dict(first_call_ms=first, warm_median_ms=statistics.median(times),
                            warm_min_ms=min(times), warm_max_ms=max(times), metrics=metrics.copy())
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                          timing='synchronized end-to-end, including allocation and final readback',
                          note='first call is not a fresh-process JIT benchmark', results=rows),indent=2))


if __name__ == '__main__':
    main()
