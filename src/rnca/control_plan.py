"""Cached device bytecode and independent CPU control/packed-weight reference."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from rasm import ALU_ARITY, assemble
from fused_plan import packed_alu

READ, WRITE, COMMIT, BR, JMP, IN, OUT, HALT = range(100, 108)


@dataclass
class Program:
    code: np.ndarray
    initial: np.ndarray
    slots: int
    entry: int
    operations: tuple
    ir: object = None


@lru_cache(maxsize=32)
def compile_program(source):
    slots, labels, instructions, entry = assemble(source)
    from compiler.ir import build_rasm_ir
    shared_ir=build_rasm_ir(source)
    names = sorted({arg for _, args in instructions for arg in args if arg.startswith('%')})
    registers = {name: i for i, name in enumerate(names)}
    initial = [0] * len(names)
    constants = {}

    def ref(token):
        if token.startswith('%'):
            return registers[token]
        value = int(token)
        if not -(2**31) <= value < 2**31:
            raise ValueError('i32 literal out of range')
        if value not in constants:
            constants[value] = len(initial)
            initial.append(value)
        return constants[value]

    # Reject undefined temporaries before a device run can read uninitialized data.
    successors = [[] for _ in instructions]
    for block in shared_ir.blocks.values():
        for i in range(block.start,block.stop-1): successors[i]=[i+1]
        if block.stop:
            successors[block.stop-1]=[shared_ir.blocks[target].start for target in block.successors]
    reachable, queue = set(), [labels[entry]]
    while queue:
        i = queue.pop()
        if i in reachable:
            continue
        if not 0 <= i < len(instructions):
            raise ValueError('program falls through without HALT')
        reachable.add(i)
        queue.extend(successors[i])
    predecessors = {i: [] for i in reachable}
    for i in reachable:
        for target in successors[i]:
            predecessors[target].append(i)
    definitions = {i: ({instructions[i][1][0]} if instructions[i][0] in ALU_ARITY
                       or instructions[i][0] in {'READ', 'IN', 'QUERY.GT', 'ALLOC', 'LOAD', 'RRECALL'} else set()) for i in reachable}
    before = {i: set(names) for i in reachable}
    after = {i: set(names) for i in reachable}
    changed = True
    while changed:
        changed = False
        for i in sorted(reachable):
            incoming = (set() if i == labels[entry] else
                        set.intersection(*(after[j] for j in predecessors[i])))
            outgoing = incoming | definitions[i]
            if incoming != before[i] or outgoing != after[i]:
                before[i], after[i] = incoming, outgoing
                changed = True
    for i in reachable:
        op, args = instructions[i]
        used = (args[1:] if op in ALU_ARITY or op in {'WRITE','QUERY.GT','ALLOC','LOAD'} else
                args if op == 'STORE' else args[:1] if op in {'OUT', 'BR', 'UPDATE', 'FREE', 'RUPDATE', 'RPROJECT'} else ())
        if any(token.startswith('%') and token not in before[i] for token in used):
            raise ValueError(f'undefined temporary at instruction {i}')

    operations = tuple(sorted({op for op, _ in instructions if op in ALU_ARITY}))
    code = []
    for op, args in instructions:
        row = [0] * 5
        if op in ALU_ARITY:
            row = [operations.index(op), registers[args[0]], *map(ref, args[1:])]
            row += [0] * (5 - len(row))
        elif op == 'READ':
            row[:3] = [READ, registers[args[0]], slots[args[1]]]
        elif op == 'WRITE':
            row[:3] = [WRITE, slots[args[0]], ref(args[1])]
        elif op == 'BR':
            row[:4] = [BR, ref(args[0]), labels[args[1]], labels[args[2]]]
        elif op == 'JMP':
            row[:2] = [JMP, labels[args[0]]]
        elif op == 'IN':
            row[:2] = [IN, registers[args[0]]]
        elif op == 'OUT':
            row[:2] = [OUT, ref(args[0])]
        elif op == 'UPDATE':
            row[:2] = [108, ref(args[0])]
        elif op == 'ALLOC':
            row[:4] = [111, registers[args[0]], ref(args[1]), ref(args[2])]
        elif op == 'FREE':
            row[:2] = [112, ref(args[0])]
        elif op == 'LOAD':
            row[:4] = [113, registers[args[0]], ref(args[1]), ref(args[2])]
        elif op == 'STORE':
            row[:4] = [114, *map(ref,args)]
        elif op == 'RRECALL':
            row[:2] = [119, registers[args[0]]]
        elif op in ('RUPDATE','RPROJECT'):
            row[:2] = [115 if op=='RUPDATE' else 116, ref(args[0])]
        elif op == 'PROJECT':
            row[0] = 109
        elif op == 'QUERY.GT':
            row[:4] = [110, registers[args[0]], ref(args[1]), ref(args[2])]
        else:
            row[0] = {'COMMIT': COMMIT, 'HALT': HALT}[op]
        code.append(row)
    return Program(np.asarray(code, np.int32), np.asarray(initial, np.int32),
                   len(slots), labels[entry], operations, shared_ir)


def run_reference(source, limit=10000, input_bytes=b''):
    p = compile_program(source)
    if np.any(p.code[:,0]>=108):
        raise ValueError('integer reference does not accept hybrid instructions')
    regs = p.initial.copy()
    state = np.zeros(p.slots, np.int32)
    pending = {}
    incoming = iter(input_bytes)
    output = []
    pc = p.entry
    for _ in range(limit):
        if not 0 <= pc < len(p.code):
            raise ValueError('program counter out of range')
        op, d, a, b, c = map(int, p.code[pc])
        pc += 1
        if op < 100:
            operation = p.operations[op]
            refs = (a, b, c)[:ALU_ARITY[operation]]
            regs[d] = packed_alu(operation).evaluate([regs[i] for i in refs])
        elif op == READ:
            regs[d] = state[a]
        elif op == WRITE:
            pending[d] = regs[a]
        elif op == COMMIT:
            for slot, value in pending.items():
                state[slot] = value
            pending.clear()
        elif op == BR:
            pc = a if regs[d] else b
        elif op == JMP:
            pc = d
        elif op == IN:
            regs[d] = next(incoming, -1)
        elif op == OUT:
            output.append(int(regs[d]))
        elif op == HALT:
            if pending:
                raise ValueError('halt with uncommitted writes')
            return output
    raise ValueError('execution budget exhausted')
