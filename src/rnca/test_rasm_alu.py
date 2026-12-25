"""Differential checks against the i32 reference semantics."""
import operator
import random
import unittest

import numpy as np
import torch

from rasm import ALU_ARITY, MASK, compile_circuit, ir, run, signed


def reference(op, args):
    a, *rest = args
    b = rest[0] if rest else 0
    if op.startswith("CMP."):
        relation = op[4:]
        if relation.startswith("U"):
            a, b, relation = a & MASK, b & MASK, relation[1:]
        return int(getattr(operator, relation.lower())(a,b))
    if op in ("DIV","MOD"):
        if b == 0:
            return -1 if op == "DIV" else a
        quotient = abs(a)//abs(b) * (-1 if (a<0)!=(b<0) else 1)
        return signed(quotient&MASK) if op=="DIV" else a-quotient*b
    operations = {
        "MUL": lambda: a*b, "ADD": lambda: a+b, "SUB": lambda: a-b, "NEG": lambda: -a,
        "AND": lambda: a&b, "OR": lambda: a|b, "XOR": lambda: a^b, "NOT": lambda: ~a,
        "SHL": lambda: a<<(b&31), "SHR": lambda: (a&MASK)>>(b&31),
        "SAR": lambda: a>>(b&31), "SELECT": lambda: b if a else rest[1],
    }
    return signed(operations[op]() & MASK)


class ALUTest(unittest.TestCase):
    def check_device(self, device):
        rng = random.Random(22001)
        bounds = [-2**31, -1, 0, 1, 31, 32, 2**31-1]

        for op, arity in ALU_ARITY.items():
            cases = [tuple(bounds[(i+j)%len(bounds)] for j in range(arity))
                     for i in range(len(bounds))]
            cases += [(-2**31,-1),(-2**31,0),(0,0),(-7,3),(7,-3)] if op in ("DIV","MOD") else []
            cases += [tuple(rng.randrange(-2**31,2**31) for _ in range(arity))
                      for _ in range(24)]
            graph, columns = compile_circuit(op)
            packets = [sum((v&MASK)<<(32*i) for i,v in enumerate(args)) for args in cases]
            if device=="cuda":
                from rasm_gpu import WeightExecutor

                executor=WeightExecutor(graph,len(cases))
                result=executor.step(executor.embed(packets))[:,columns].tolist()
            else:
                x=np.zeros((len(cases),len(graph.dims)))
                x[:,0]=1
                for column in graph.token_fns:
                    x[:,column]=[graph.feature_value(column,p) for p in packets]
                for node in graph.nodes:
                    ir.eval_ffn(node,x,np.ones(len(cases),dtype=bool),True)
                result=x[:,columns].tolist()
            for args, output in zip(cases,result):
                with self.subTest(op=op, args=args, device=device):
                    self.assertTrue(all(bit in (0,1) for bit in output))
                    got=signed(sum(int(bit)<<i for i,bit in enumerate(output)))
                    self.assertEqual(got, reference(op,args))
        lines=["main:"]
        want=[]
        for i,(op, arity) in enumerate(ALU_ARITY.items()):
            args = (-7, 3, -2147483648)[:arity]
            lines.extend((f"{op} %r{i}, "+", ".join(map(str,args)), f"OUT %r{i}"))
            want.append(reference(op,args))
        lines.append("HALT")
        self.assertEqual(run("\n".join(lines),device),want)

    def test_cpu(self):
        self.check_device("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self.check_device("cuda")


if __name__ == "__main__":
    unittest.main()
