"""Torch-device backend for the predicated DAG machine.

No device is hard-coded: pass ``device="cpu"``, ``"cuda"``, ``"mps"`` or a
``torch.device``.  The same graph therefore runs on any torch-supported GPU.
"""
from __future__ import annotations

from collections import Counter
import torch

from .ir import Graph
from .reference import MachineFallback
from .tensor_bigint import Rat


class TorchBackend:
    name = "torch"

    def __init__(self, device="cpu") -> None:
        self.device = torch.device(device)
        self.stats: Counter = Counter()

    def execute(self, graph: Graph, inputs: dict[str, int] | None = None):
        inputs = inputs or {}
        values: list[Rat | None] = [None] * len(graph.nodes)

        def evaluate(index: int) -> Rat:
            cached = values[index]
            if cached is not None:
                return cached
            node = graph.nodes[index]
            op = node.op
            self.stats["ops"] += 1
            self.stats[op] += 1
            if op == "select":
                cond, yes, no = node.args
                self.stats["selects"] += 1
                # This executor handles one scalar graph. Resolve the predicate
                # before evaluating either branch to suppress inactive faults.
                value = evaluate(no if evaluate(cond).num.is_zero().item() else yes)
                values[index] = value
                return value

            args = [evaluate(i) for i in node.args]
            if op == "const":
                value = Rat.from_ints([int(node.const)], self.device)
            elif op == "input":
                if node.const not in inputs:
                    raise MachineFallback(f"missing input: {node.const}")
                value = Rat.from_ints([int(inputs[node.const])], self.device)
            elif op == "neg":
                value = args[0].negate()
            elif op == "add":
                value = args[0].add(args[1])
            elif op == "sub":
                value = args[0].sub(args[1])
            elif op == "mul":
                value = args[0].mul(args[1])
            elif op == "truediv":
                value = args[0].truediv(args[1])
            elif op == "floordiv":
                value = args[0].floordiv(args[1])
            elif op == "mod":
                value = args[0].mod(args[1])
            elif op == "gcd":
                value = args[0].gcd(args[1])
            elif op == "pow":
                raise MachineFallback("power is not in the torch fast path")
            elif op == "barrier":
                value = args[0]
                self.stats["barriers"] += 1
            else:
                raise MachineFallback(f"unsupported op: {op}")
            values[index] = value
            return value

        evaluate(graph.root)
        return values

    @staticmethod
    def render(value: Rat) -> str:
        return value.render()
