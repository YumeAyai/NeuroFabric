"""Backend-neutral bounded DAG machine for the NeuroFabric calculator line."""
from .ir import (
    Graph, GraphBuilder, Node, UnsupportedExpression, compile_expression,
)
from .reference import MachineFallback, ReferenceBackend
from .tensor_backend import TorchBackend

__all__ = [
    "Graph", "GraphBuilder", "Node", "UnsupportedExpression",
    "compile_expression", "MachineFallback", "ReferenceBackend",
    "TorchBackend",
]
