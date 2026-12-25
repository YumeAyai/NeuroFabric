"""A small, backend-neutral predicated DAG machine for calculator expressions.

The IR deliberately has only a bounded set of value operations and one
predicated merge.  Control decisions are represented by ``select`` nodes:
both value branches are operands of the node, so a backend may evaluate both
branches before applying the mask.  This is the dual-path alternative to a
serial branch with a prediction mis-stop.

The machine state contract is:

* all temporaries are 64 decimal digits (16 limbs, base 10^4);
* at most ``max_registers`` live SSA values may coexist;
* reaching an unsupported operation, overflow, a zero divisor or an unresolved
  bounded loop is a *pre-commit fallback*;
* fallback never changes the last committed result;
* a final ``barrier`` node separates speculative evaluation from commit.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re


BASE = 10_000
LIMBS = 16
MAX_DIGITS = 64
MAX_VALUE = 10 ** MAX_DIGITS


class UnsupportedExpression(Exception):
    """The expression cannot be lowered by this front end."""


@dataclass(frozen=True)
class Node:
    op: str
    args: tuple[int, ...] = ()
    const: object | None = None

    def __post_init__(self):
        if self.op in {"const", "input"} and self.const is None:
            raise ValueError(f"{self.op} node needs a constant")
        if self.op not in {
            "const", "input", "neg", "add", "sub", "mul", "truediv",
            "floordiv", "mod", "gcd", "pow", "select", "barrier",
        }:
            raise ValueError(f"unknown op: {self.op}")


@dataclass
class Graph:
    nodes: list[Node]
    root: int
    inputs: tuple[str, ...] = ()
    source: str = ""

    def validate(self) -> None:
        if not self.nodes:
            raise ValueError("empty graph")
        for i, node in enumerate(self.nodes):
            if any(arg >= i or arg < 0 for arg in node.args):
                raise ValueError(f"node {i} is not topologically ordered")
            required = {
                "const": 0, "input": 0, "neg": 1, "barrier": 1,
                "add": 2, "sub": 2, "mul": 2, "truediv": 2,
                "floordiv": 2, "mod": 2, "gcd": 2, "pow": 2,
                "select": 3,
            }[node.op]
            if len(node.args) != required:
                raise ValueError(f"node {i} has {len(node.args)} args, wants {required}")
        if not 0 <= self.root < len(self.nodes):
            raise ValueError("bad root")
        if self.nodes[self.root].op not in {"barrier", "select"}:
            # A single-value result may be committed directly, but all graphs
            # produced by compile_expression() carry the explicit barrier.
            pass

    def live_peak(self) -> int:
        """Conservative upper bound on simultaneously live SSA values."""
        last: dict[int, int] = {}
        for i, node in enumerate(self.nodes):
            for arg in node.args:
                last[arg] = max(last.get(arg, arg), i)
        live: set[int] = set()
        peak = 0
        for i, node in enumerate(self.nodes):
            needed = {i}
            needed.update(node.args)
            needed.update(j for j in live if last.get(j, j) > i)
            peak = max(peak, len(needed))
            live = {j for j in live if last.get(j, j) > i}
            if last.get(i, -1) > i or i == self.root:
                live.add(i)
        return peak

    def summary(self) -> dict:
        return {
            "nodes": len(self.nodes),
            "ops": sorted({n.op for n in self.nodes}),
            "inputs": len(self.inputs),
            "live_peak": self.live_peak(),
            "barrier": self.nodes[self.root].op == "barrier",
        }


class GraphBuilder:
    """SSA builder with structural common-subexpression elimination."""

    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self.inputs: list[str] = []
        self._cache: dict[tuple, int] = {}

    def _intern(self, op: str, args: tuple[int, ...] = (), const=None) -> int:
        key = (op, args, const)
        if key in self._cache:
            return self._cache[key]
        idx = len(self.nodes)
        self.nodes.append(Node(op, args, const))
        self._cache[key] = idx
        return idx

    def const(self, value: int) -> int:
        return self._intern("const", (), int(value))

    def input(self, name: str) -> int:
        if name in self.inputs:
            return self._intern("input", (), name)
        self.inputs.append(name)
        return self._intern("input", (), name)

    def op(self, name: str, *args: int) -> int:
        return self._intern(name, tuple(args))

    def finish(self, root: int, source: str = "", *, barrier: bool = True) -> Graph:
        if barrier:
            root = self._intern("barrier", (root,))
        graph = Graph(self.nodes, root, tuple(self.inputs), source)
        graph.validate()
        return graph


class ExpressionParser:
    """Recursive-descent front end matching the calculator's precedence."""

    _token = re.compile(
        r"\s*(?:(?P<num>\d+(?:\.\d+)?)|(?P<ident>[A-Za-z_][A-Za-z_0-9]*)"
        r"|(?P<op>\*\*|//|[-+*/%^(),]))"
    )

    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens: list[tuple[str, str]] = []
        pos = 0
        while pos < len(text):
            match = self._token.match(text, pos)
            if not match:
                raise UnsupportedExpression(f"cannot tokenize at {pos}")
            pos = match.end()
            kind = "num" if match.group("num") else (
                "ident" if match.group("ident") else "op")
            self.tokens.append((kind, match.group(kind)))
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, value: str | None = None) -> tuple[str, str]:
        token = self.peek()
        if token is None:
            raise UnsupportedExpression("unexpected end of expression")
        if value is not None and token[1] != value:
            raise UnsupportedExpression(f"expected {value}, got {token[1]}")
        self.pos += 1
        return token

    def parse(self, builder: GraphBuilder) -> int:
        result = self._expr(builder)
        if self.peek() is not None:
            raise UnsupportedExpression(f"trailing token: {self.peek()[1]}")
        return result

    def _expr(self, b: GraphBuilder) -> int:
        value = self._term(b)
        while (tok := self.peek()) and tok[1] in {"+", "-"}:
            self.take()
            rhs = self._term(b)
            value = b.op("add" if tok[1] == "+" else "sub", value, rhs)
        return value

    def _term(self, b: GraphBuilder) -> int:
        value = self._factor(b)
        while (tok := self.peek()) and tok[1] in {"*", "/", "//", "%"}:
            self.take()
            rhs = self._factor(b)
            name = {"*": "mul", "/": "truediv", "//": "floordiv", "%": "mod"}[tok[1]]
            value = b.op(name, value, rhs)
        return value

    def _factor(self, b: GraphBuilder) -> int:
        if (tok := self.peek()) and tok[1] in {"+", "-"}:
            self.take()
            value = self._factor(b)
            return value if tok[1] == "+" else b.op("neg", value)
        return self._power(b)

    def _power(self, b: GraphBuilder) -> int:
        value = self._atom(b)
        if (tok := self.peek()) and tok[1] in {"**", "^"}:
            self.take()
            rhs = self._factor(b)
            value = b.op("pow", value, rhs)
        return value

    def _atom(self, b: GraphBuilder) -> int:
        kind, text = self.take()
        if kind == "num":
            if "." in text:
                raise UnsupportedExpression("decimal literals are still a fallback")
            return b.const(int(text))
        if kind == "ident":
            if text not in {"gcd", "select"}:
                raise UnsupportedExpression(f"unknown function: {text}")
            self.take("(")
            left = self._expr(b)
            self.take(",")
            right = self._expr(b)
            if text == "select":
                self.take(",")
                otherwise = self._expr(b)
                self.take(")")
                return b.op("select", left, right, otherwise)
            self.take(")")
            return b.op("gcd", left, right)
        if text == "(":
            value = self._expr(b)
            self.take(")")
            return value
        raise UnsupportedExpression(f"unexpected token: {text}")


def compile_expression(
    source: str, *, max_registers: int = 32, max_nodes: int = 256
) -> Graph:
    builder = GraphBuilder()
    root = ExpressionParser(source).parse(builder)
    graph = builder.finish(root, source, barrier=True)
    if len(graph.nodes) > max_nodes:
        raise UnsupportedExpression("graph node bound exceeded")
    if graph.live_peak() > max_registers:
        raise UnsupportedExpression("register bound exceeded")
    return graph
