"""Experimental PyTorch/MPS execution of existing packed FFN weights.
Host schedules groups; this is NOT a fused or persistent Metal implementation.
"""
import torch


class MPSWeights:
    def __init__(self, plan):
        self.plan = plan
        self.ai = torch.from_numpy(plan.a_index.astype('int64')).to('mps')
        self.bi = torch.from_numpy(plan.b_index.astype('int64')).to('mps')
        self.aw = torch.from_numpy(plan.a_weight).to('mps')
        self.bw = torch.from_numpy(plan.b_weight).to('mps')
        self.cf = torch.from_numpy(plan.coef).to('mps')
        self.outs = [torch.from_numpy(row[row >= 0].astype('int64')).to('mps')
                     for row in plan.outputs]
        self.feature_columns = torch.tensor(plan.features[:, 0],device='mps',dtype=torch.int64)
        self.feature_operands = torch.tensor(plan.features[:, 1],device='mps',dtype=torch.int64)
        self.feature_bits = torch.tensor(plan.features[:, 2],device='mps',dtype=torch.int32)
        self.results = torch.tensor(plan.results,device='mps',dtype=torch.int64)

    @torch.inference_mode()
    def evaluate(self, cases):
        operands = torch.tensor(cases, device='mps', dtype=torch.int64)
        x = torch.zeros((len(cases),self.plan.dims), device='mps',dtype=torch.float32)
        x[:, 0] = 1
        features = ((operands[:,self.feature_operands] >> self.feature_bits) & 1).float()
        x[:,self.feature_columns] = features
        for group, out in enumerate(self.outs):
            a = (x[:,self.ai[group]] * self.aw[group]).sum(dim=-1)
            b = (x[:,self.bi[group]] * self.bw[group]).sum(dim=-1)
            values = (self.cf[group] * a * b.relu()).sum(dim=-1)
            x[:,out] = x[:,out] + values[:,:len(out)]
        bits = x[:,self.results].cpu()
        if not bool(((bits == 0) | (bits == 1)).all()):
            raise RuntimeError('weight circuit returned non-bit')
        output = []
        for row in bits.tolist():
            word = sum(int(bit) << i for i,bit in enumerate(row))
            output.append(word - 2**32 if word & 2**31 else word)
        return output


def run_host_program(source, input_bytes=b'', limit=10000, executors=None):
    """Compatibility prototype: CPU state/control, MPS weight ALU, sync per ALU.
    Supports the legacy integer ISA only; no persistent session or dynamic ISA.
    """
    import numpy as np
    from control_plan import compile_program
    from fused_plan import packed_alu
    from rasm import ALU_ARITY
    p=compile_program(source)
    if np.any(p.code[:,0] > 107):
        raise ValueError('MPS prototype supports legacy integer ISA only')
    regs=p.initial.copy()
    state=np.zeros(p.slots,dtype=np.int32)
    pending={}
    if executors is None:
        executors={}
    output=[]
    incoming=iter(input_bytes)
    pc=p.entry
    for _ in range(limit):
        if not 0 <= pc < len(p.code):
            raise ValueError('program counter out of range')
        op,d,a,b,c=map(int,p.code[pc])
        pc+=1
        if op < 100:
            operation=p.operations[op]
            if operation not in executors:
                executors[operation]=MPSWeights(packed_alu(operation))
            refs=(a,b,c)[:ALU_ARITY[operation]]
            regs[d]=executors[operation].evaluate([[int(regs[i]) for i in refs]])[0]
        elif op==100:
            regs[d]=state[a]
        elif op==101:
            pending[d]=regs[a]
        elif op==102:
            for slot,value in pending.items():
                state[slot]=value
            pending.clear()
        elif op==103:
            pc=a if regs[d] else b
        elif op==104:
            pc=d
        elif op==105:
            regs[d]=next(incoming,-1)
        elif op==106:
            output.append(int(regs[d]))
        elif op==107:
            if pending:
                raise ValueError('halt with uncommitted writes')
            return output
    raise ValueError('execution budget exhausted')
