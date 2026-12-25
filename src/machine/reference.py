"""Cheap exact reference semantics for the predicated DAG machine."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from math import gcd as math_gcd

from .ir import Graph, MAX_VALUE


class MachineFallback(Exception):
    """A bounded machine operation asked for an external fallback."""


def _check(value: Fraction) -> Fraction:
    if value.denominator == 0:
        raise MachineFallback("zero denominator")
    if abs(value.numerator) >= MAX_VALUE or value.denominator >= MAX_VALUE:
        raise MachineFallback("64-digit bound exceeded")
    return value


class ReferenceBackend:
    """Python-int/Fraction semantics.  It is the differential-test oracle."""

    name = "reference"

    def __init__(self) -> None:
        self.stats: Counter = Counter()

    def execute(self, graph: Graph, inputs: dict[str, int | Fraction] | None = None):
        inputs = inputs or {}
        values: list[Fraction | None] = [None] * len(graph.nodes)

        def evaluate(index: int) -> Fraction:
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
                value = evaluate(yes if evaluate(cond) != 0 else no)
                values[index] = value
                return value

            args = [evaluate(i) for i in node.args]
            if op == "const":
                value = Fraction(node.const)
            elif op == "input":
                if node.const not in inputs:
                    raise MachineFallback(f"missing input: {node.const}")
                value = Fraction(inputs[node.const])
            elif op == "neg":
                value = -args[0]
            elif op == "add":
                value = args[0] + args[1]
            elif op == "sub":
                value = args[0] - args[1]
            elif op == "mul":
                value = args[0] * args[1]
            elif op == "truediv":
                if args[1] == 0:
                    raise MachineFallback("division by zero")
                value = args[0] / args[1]
            elif op == "floordiv":
                a, b = args
                if a.denominator != 1 or b.denominator != 1:
                    raise MachineFallback("floor division needs integers")
                if b == 0:
                    raise MachineFallback("division by zero")
                value = Fraction(a.numerator // b.numerator)
            elif op == "mod":
                a, b = args
                if a.denominator != 1 or b.denominator != 1:
                    raise MachineFallback("modulo needs integers")
                if b == 0:
                    raise MachineFallback("division by zero")
                value = Fraction(a.numerator % b.numerator)
            elif op == "gcd":
                a, b = args
                if a.denominator != 1 or b.denominator != 1:
                    raise MachineFallback("gcd needs integers")
                value = Fraction(math_gcd(abs(a.numerator), abs(b.numerator)))
            elif op == "pow":
                a, e = args
                if a.denominator != 1 or e.denominator != 1:
                    raise MachineFallback("power needs integers")
                if not 0 <= e.numerator <= 999:
                    raise MachineFallback("power exponent outside 0..999")
                value = Fraction(a.numerator ** e.numerator)
            elif op == "barrier":
                value = args[0]
                self.stats["barriers"] += 1
            else:
                raise MachineFallback(f"unsupported op: {op}")
            values[index] = _check(value)
            return value

        evaluate(graph.root)
        return values

    @staticmethod
    def render(value: Fraction) -> str:
        if value.denominator == 1:
            return str(value.numerator)
        return f"{value.numerator}/{value.denominator}"
