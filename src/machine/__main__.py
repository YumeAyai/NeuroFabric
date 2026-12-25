"""Explicit entry points for graph execution and RV compatibility."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

from .machine import Machine
from .reference import ReferenceBackend

ROOT = Path(__file__).resolve().parents[2]


def graph(args):
    if args.backend == "torch":
        from .tensor_backend import TorchBackend

        backend = TorchBackend(args.device)
    else:
        backend = ReferenceBackend()
    machine = Machine(backend)
    prefill = model_prefill(args.model_base, args.device) if args.model_base else None
    success = True
    for expression in args.expression:
        start = perf_counter()
        result = machine.run(expression)
        elapsed = (perf_counter() - start) * 1000
        row = result.as_dict()
        row.update(backend=backend.name, graph_ms=elapsed, rv_instructions=0, chip_tokens=0)
        if args.backend == "torch":
            row["graph_device"] = str(backend.device)
        if prefill is not None and result.route == "machine":
            row.update(prefill(expression, result.value))
        print(json.dumps(row), flush=True)
        success &= result.route == "machine"
    return 0 if success else 1


def model_prefill(base, device):
    """Append host-generated tool frames to the unmodified language backbone."""
    import torch
    from tokenizers import Tokenizer

    sys.path.insert(0, str(ROOT / "src/qwen_front"))
    from front import load
    from verify import call, reply

    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    model = load(base=base, device=device, install=False)
    cache = None

    @torch.inference_mode()
    def append(expression, value):
        nonlocal cache
        request = tokenizer.encode(call(expression), add_special_tokens=False).ids
        response = reply(tokenizer, value)
        start = perf_counter()
        ids = torch.tensor([request + response], device=device)
        previous = cache.get_seq_length() if cache is not None else 0
        output = model(input_ids=ids, past_key_values=cache, use_cache=True,
                       logits_to_keep=1)
        cache = output.past_key_values
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        positions = cache.get_seq_length()
        if positions != previous + len(request) + len(response):
            raise RuntimeError("unexpected tool transcript cache length")
        return {"prefill_ms": (perf_counter() - start) * 1000,
                "response_tokens": len(response), "cache_positions": positions}

    return append


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="route", required=True)
    graph_parser = subparsers.add_parser("graph")
    graph_parser.add_argument("expression", nargs="+")
    graph_parser.add_argument("--model-base", type=Path)
    graph_parser.add_argument("--device", default="cpu")
    graph_parser.add_argument("--backend", choices=("reference", "torch"), default="reference")
    graph_parser.set_defaults(run=graph)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
