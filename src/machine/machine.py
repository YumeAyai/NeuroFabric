"""Executor with an explicit pre-commit fallback and stale-result contract."""
from __future__ import annotations

from dataclasses import dataclass

from .ir import Graph, UnsupportedExpression, compile_expression
from .reference import MachineFallback


@dataclass
class RunResult:
    source: str
    route: str
    value: str | None
    fallback: str | None
    graph: Graph | None
    last_committed: str | None

    def as_dict(self) -> dict:
        return {
            "source": self.source,
            "route": self.route,
            "value": self.value,
            "fallback": self.fallback,
            "last_committed": self.last_committed,
            "graph": self.graph.summary() if self.graph else None,
        }


class Machine:
    """One bounded result register; a failed run never overwrites it."""

    def __init__(self, backend, *, max_registers: int = 32, max_nodes: int = 256):
        self.backend = backend
        self.max_registers = max_registers
        self.max_nodes = max_nodes
        self.last_committed: str | None = None
        self.runs = 0
        self.fallbacks = 0

    def reset(self) -> None:
        self.last_committed = None
        self.runs = 0
        self.fallbacks = 0

    def run(self, source: str, inputs: dict[str, int] | None = None) -> RunResult:
        self.runs += 1
        graph = None
        try:
            graph = compile_expression(
                source, max_registers=self.max_registers, max_nodes=self.max_nodes
            )
            values = self.backend.execute(graph, inputs)
            rendered = self.backend.render(values[graph.root])
            self.last_committed = rendered
            return RunResult(source, "machine", rendered, None, graph, rendered)
        except (UnsupportedExpression, MachineFallback, ZeroDivisionError) as exc:
            self.fallbacks += 1
            return RunResult(
                source, "fallback", None, str(exc) or type(exc).__name__,
                graph, self.last_committed,
            )
