"""Portable packing of FFN weight circuits; no Torch/CUDA import required."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from rasm import compile_circuit, ir


def power2(n):
    return 1 << max(0, int(n - 1).bit_length())


@dataclass
class PackedCircuit:
    dims: int
    a_index: np.ndarray
    a_weight: np.ndarray
    b_index: np.ndarray
    b_weight: np.ndarray
    coef: np.ndarray
    outputs: np.ndarray
    features: np.ndarray
    results: np.ndarray

    def evaluate(self, operands):
        """Independent packed-table CPU executor for differential validation."""
        x = np.zeros(self.dims, dtype=np.float32)
        x[0] = 1
        for column, operand, bit in self.features:
            x[column] = (int(operands[operand]) >> bit) & 1
        for ai, aw, bi, bw, cf, outputs in zip(
                self.a_index, self.a_weight, self.b_index, self.b_weight,
                self.coef, self.outputs):
            a = (x[ai] * aw).sum(axis=2)
            b = (x[bi] * bw).sum(axis=2)
            values = (cf * a * np.maximum(b, 0)).sum(axis=1)
            valid = outputs >= 0
            x[outputs[valid]] += values[valid]
        bits = x[self.results]
        if not np.isin(bits, (0, 1)).all():
            raise RuntimeError('packed circuit returned non-bit')
        value = sum(int(bit) << i for i, bit in enumerate(bits))
        return value - 2**32 if value & 2**31 else value


def pack(circuit, results, features=(), width=8):
    if len(circuit.dims) > 16384:
        raise ValueError('circuit exceeds fused residual limit (16384)')
    if any(not isinstance(node, ir.FFN) for node in circuit.nodes):
        raise ValueError('fused execution supports FFN circuits only')
    groups = []
    for level in sorted({node.level for node in circuit.nodes}):
        nodes = [node for node in circuit.nodes if node.level == level]
        if len({n.out for n in nodes}) != len(nodes):
            raise ValueError('same-level output collisions require legacy executor')
        for start in range(0, len(nodes), width):
            groups.append(nodes[start:start + width])
    terms = power2(max((len(n.terms) for n in circuit.nodes), default=1))
    fanin = power2(max((len(e.terms) for n in circuit.nodes
                       for _, a, b in n.terms for e in (a, b)), default=1))
    if width * terms * fanin > 65536:
        raise ValueError('circuit exceeds fused tile limit')
    shape = (len(groups), width, terms, fanin)
    ai, bi = np.zeros(shape, np.int32), np.zeros(shape, np.int32)
    aw, bw = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    cf = np.zeros(shape[:3], np.float32)
    outputs = np.full(shape[:2], -1, np.int32)
    for g, nodes in enumerate(groups):
        for row, node in enumerate(nodes):
            outputs[g, row] = node.out
            for t, (coef, a, b) in enumerate(node.terms):
                cf[g, row, t] = float(coef)
                for expr, indices, weights in ((a, ai, aw), (b, bi, bw)):
                    for k, (col, weight) in enumerate(expr.terms.items()):
                        indices[g, row, t, k] = col
                        weights[g, row, t, k] = float(weight)
    return PackedCircuit(len(circuit.dims), ai, aw, bi, bw, cf, outputs,
                         np.asarray(features, np.int32).reshape(-1, 3),
                         np.asarray(results, np.int32))


@lru_cache(maxsize=32)
def packed_alu(operation):
    circuit, results = compile_circuit(operation)
    features = []
    for column in circuit.token_fns:
        # Explicit names avoid packing >64-bit operand packets on the GPU.
        name = circuit.dims[column].name
        operand, bit = name.removeprefix('operand').split('.')
        features.append((column, int(operand), int(bit)))
    return pack(circuit, results, features)
