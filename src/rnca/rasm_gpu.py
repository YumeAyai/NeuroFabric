"""Lower each RASM basic block to one composed weight graph."""
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock

import torch

from rasm import ALU_ARITY, Circ, bits, lower_alu
from src.circuit.triton_exec import Executor2


class WeightExecutor(Executor2):
    # Keep wide sparse rows within Ada's per-block shared memory limit.
    BLOCK = 16

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._enqueue_lock = Lock()

    def step(self, x):
        # A cached legacy executor owns an intermediate buffer. Keep a full step's
        # enqueue sequence together when Python callers share a CUDA stream.
        with self._enqueue_lock:
            return super().step(x)


@dataclass
class Block:
    executor: Executor2
    inputs: dict
    outputs: dict
    destinations: torch.Tensor
    writes: torch.Tensor
    observations: torch.Tensor
    terminator: tuple
    pending: dict


def find_diamond(program, labels, targets):
    """Recognize two pure ALU arms, parallel object writes, and a common join."""
    starts=set(labels.values())
    arms=[]
    for target in targets:
        start=labels[target]
        end=min((i for i in starts if i>start),default=len(program))
        arm=program[start:end]
        if len(arm)<3 or arm[-1][0]!="JMP":return None
        write_start=len(arm)-2
        while write_start>=0 and arm[write_start][0]=="WRITE":write_start-=1
        write_start+=1
        writes=arm[write_start:-1]
        compute=arm[:write_start]
        if not writes or not all(op in ALU_ARITY for op,_ in compute):return None
        defined={args[0] for _,args in compute}
        if (len(defined)!=len(compute) or
            any(arg in defined for i,(_,args) in enumerate(program)
                if not start<=i<end for arg in args)):
            return None
        seen=set()
        for _,args in compute:
            if any(arg in defined and arg not in seen for arg in args[1:]):return None
            seen.add(args[0])
        arms.append((compute,writes,arm[-1]))
    (yes_ops,yes_writes,yes_end),(no_ops,no_writes,no_end)=arms
    if yes_end!=no_end:return None
    if [args[0] for _,args in yes_writes] != [args[0] for _,args in no_writes]:return None
    # Write operands may be arm-local temporaries or values already present in
    # the saved block temps; compile_block's value() resolves both.  No extra
    # filter is needed here.
    return (yes_ops,yes_writes,yes_end),(no_ops,no_writes,no_end)


def compile_block(program, start, boundaries, slots, temp_names, pending_slots, labels, speculate, engine="legacy"):
    return _cached_block(tuple(program), start, frozenset(boundaries), tuple(slots.items()),
                         frozenset(temp_names), tuple(pending_slots), tuple(labels.items()),
                         speculate, engine, torch.cuda.current_device(),
                         torch.cuda.current_stream().cuda_stream)


@lru_cache(maxsize=32)
def _cached_block(program, start, boundaries, slot_items, temp_names, pending_slots, label_items,
                  speculate, engine, device_index, stream_id):
    slots, labels = dict(slot_items), dict(label_items)
    circuit = Circ()
    inputs, outputs, writes = {}, {}, {}
    temps, state, pending = {}, {}, {}
    observations = []
    input_refs = {}

    def input_bits(source):
        if source not in inputs:
            refs = [circuit.token_feature(f"{source}.{i}",lambda _:0) for i in range(32)]
            inputs[source] = [next(iter(ref.terms)) for ref in refs]
            input_refs[source] = refs
        return input_refs[source]

    def value(token):
        if token.startswith("%"):
            if token not in temps:
                temps[token] = input_bits(("temp",token))
            return temps[token]
        integer = int(token)
        if not -(2**31) <= integer < 2**31:
            raise ValueError("i32 literal out of range")
        return [circuit.one*int(bit) for bit in bits(integer)]

    def columns(expressions, stem):
        return [next(iter(circuit.node(circuit.t_and([bit]),f"{stem}.{i}").terms))
                for i,bit in enumerate(expressions)]

    for slot in pending_slots:
        pending[slot] = input_bits(("pending",slot))
    assigned = set()
    position=start
    while position < len(program):
        if position != start and position in boundaries:
            terminator=("NEXT",(position,))
            break
        opcode,args=program[position]
        position+=1
        if opcode=="READ":
            dest,source=args
            slot=slots[source]
            if slot not in state:
                state[slot]=input_bits(("state",slot))
            temps[dest]=state[slot]
            assigned.add(dest)
        elif opcode=="WRITE":
            pending[slots[args[0]]]=value(args[1])
        elif opcode=="COMMIT":
            state.update(pending)
            writes.update(pending)
            pending.clear()
        elif opcode in ALU_ARITY:
            dest,*sources=args
            result=lower_alu(circuit,opcode,[value(src) for src in sources],f"op{position}")
            temps[dest]=result+[circuit.one*0]*(32-len(result))
            assigned.add(dest)
        elif opcode=="IN":
            terminator=(opcode,(args[0],position))
            break
        elif opcode=="OUT":
            observations.append(columns(value(args[0]),f"out{position}"))
        elif opcode=="BR":
            diamond=find_diamond(program,labels,args[1:]) if speculate else None
            if diamond:
                predicate=value(args[0])
                saved=temps.copy()
                arm_values=[]
                for arm_no,(arm_ops,arm_writes,arm_end) in enumerate(diamond):
                    temps.clear();temps.update(saved)
                    for index,(op,(dest,*sources)) in enumerate(arm_ops):
                        result=lower_alu(circuit,op,[value(src) for src in sources],
                                         f"arm{arm_no}.{index}")
                        temps[dest]=result+[circuit.one*0]*(32-len(result))
                    arm_values.append([value(args[1]) for _,args in arm_writes])
                    for (kind,name),refs in input_refs.items():
                        if kind=="temp": saved.setdefault(name,refs)
                temps.clear();temps.update(saved)
                for write_index,(_,write_args) in enumerate(diamond[0][1]):
                    target=slots[write_args[0]]
                    pending[target]=lower_alu(circuit,"SELECT",
                        [predicate,arm_values[0][write_index],arm_values[1][write_index]],
                        f"branch.select{write_index}")
                terminator=diamond[0][2]
                break
            observations.append(columns(value(args[0]),f"branch{position}"))
            terminator=(opcode,args[1:])
            break
        elif opcode in {"JMP","HALT"}:
            terminator=(opcode,args)
            break
    else:
        raise ValueError("program falls through without HALT")
    for name in sorted(assigned & temp_names):
        outputs[name]=columns(temps[name],f"temp.{name}")
    writes={slot:columns(expr,f"write.{slot}") for slot,expr in writes.items()}
    pending={slot:columns(expr,f"pending.{slot}") for slot,expr in pending.items()}
    def indices(values):
        return torch.tensor(values,device="cuda",dtype=torch.long)

    executor = None
    if engine == "fused":
        from fused_gpu import FusedExecutor
        try:
            executor = FusedExecutor(circuit)
        except ValueError:
            pass  # Unsupported/oversized graph: retain exact legacy weight execution.
    if executor is None:
        executor = WeightExecutor(circuit)
    return Block(executor,
                 {name:indices(cols) for name,cols in inputs.items()},
                 {name:indices(cols) for name,cols in outputs.items()},
                 indices(list(writes)),indices(list(writes.values())),
                 indices(observations),terminator,
                 {slot:indices(cols) for slot,cols in pending.items()})


def run_blocks(slots, labels, program, entry, limit, input_bytes=b"", speculate=False, metrics=None, engine="legacy", ir_program=None):
    """Keep state, pending writes and cross-block temporaries on the CUDA device.

    ``ir_program`` is the shared CFG/SSA IR for the same source (optional, kept
    for callers of the pre-IR signature).  When present, its block boundaries
    are authoritative so C/RASM and CUDA scheduling see the same CFG.
    """
    device="cuda"
    state=torch.zeros((len(slots),32),device=device)
    temps,pending,blocks={}, {}, {}
    boundaries=({block.start for block in ir_program.blocks.values()} if ir_program is not None
                else set(labels.values()))
    temp_names={token for op,args in program for token in
                (args[1:] if op in ALU_ARITY or op == "WRITE" else
                 args[:1] if op in {"BR","OUT"} else ()) if token.startswith("%")}
    weights=torch.tensor([1<<i for i in range(31)]+[-(1<<31)],device=device)
    output=[]
    incoming=iter(input_bytes)
    position=labels[entry]
    for _ in range(limit):
        variant=(position,tuple(sorted(pending)))
        if variant not in blocks:
            blocks[variant]=compile_block(program,position,boundaries,slots,temp_names,variant[1],labels,speculate,engine)
        block=blocks[variant]
        scratch=torch.zeros((1,block.executor.D),device=device)
        scratch[0,0]=1
        stores={"state":state,"temp":temps,"pending":pending}
        for (kind,name),columns in block.inputs.items():
            scratch[0,columns]=stores[kind][name]
        result=block.executor.step(scratch)[0]
        for name,columns in block.outputs.items():
            temps[name]=result[columns]
        if block.destinations.numel():
            payload=result[block.writes]
            # Coordinate-key DeltaNet overwrite, exactly equivalent for bit columns.
            state.index_copy_(0,block.destinations,payload)
        pending={slot:result[cols] for slot,cols in block.pending.items()}
        # A single small transfer for all visible outputs and the branch predicate.
        observed=((result[block.observations].to(torch.int64)*weights).sum(dim=1).tolist()
                  if block.observations.numel() else [])
        opcode,args=block.terminator
        if metrics is not None:
            metrics["fused_block_runs"]=metrics.get("fused_block_runs",0)+int(type(block.executor).__name__ == "FusedExecutor")
            metrics["block_runs"]=metrics.get("block_runs",0)+1
            metrics["branch_readbacks"]=metrics.get("branch_readbacks",0)+int(opcode=="BR")
            metrics["committed_slots"]=metrics.get("committed_slots",0)+block.destinations.numel()
        if opcode=="BR":
            position=labels[args[0] if observed.pop() else args[1]]
        elif opcode=="IN":
            name,position=args
            temps[name]=torch.tensor(bits(next(incoming,-1)),dtype=state.dtype,device=device)
        elif opcode=="JMP":
            position=labels[args[0]]
        elif opcode=="NEXT":
            position=args[0]
        elif opcode=="HALT":
            if pending:
                raise ValueError("halt with uncommitted writes")
            return output+observed
        output.extend(observed)
    raise ValueError("block execution budget exhausted")
