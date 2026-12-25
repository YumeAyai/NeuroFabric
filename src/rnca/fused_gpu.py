"""Experimental single-CTA FFN fusion and device-resident RASM control.

No native GPU arithmetic substitutes for RASM ALU weight circuits. Integer GPU
operations below only encode/decode bits, move state, and implement control.
"""
from functools import lru_cache
import numpy as np
import torch
import triton
import triton.language as tl
from fused_plan import pack, packed_alu
from control_plan import compile_program


@triton.jit
def _evaluate(X, AI, AW, BI, BW, CF, OD,
              GROUPS: tl.constexpr, N: tl.constexpr, T: tl.constexpr, K: tl.constexpr):
    n = tl.arange(0, N)
    t = tl.arange(0, T)
    k = tl.arange(0, K)
    offset = (n[:, None, None] * T + t[None, :, None]) * K + k[None, None, :]
    term = n[:, None] * T + t[None, :]
    # Exactly one CTA owns X. Barrier separates every group of dependent nodes.
    for group in range(GROUPS):
        base = group * N * T * K + offset
        ai = tl.load(AI + base)
        bi = tl.load(BI + base)
        a = tl.sum(tl.load(AW + base) * tl.load(X + ai, volatile=True), 2)
        b = tl.sum(tl.load(BW + base) * tl.load(X + bi, volatile=True), 2)
        val = tl.sum(tl.load(CF + group * N * T + term) * a * tl.maximum(b, 0.), 1)
        out = tl.load(OD + group * N + n)
        old = tl.load(X + out, out >= 0, other=0., volatile=True)
        tl.store(X + out, old + val, out >= 0)
        tl.debug_barrier()


@triton.jit
def _fused(X, AI, AW, BI, BW, CF, OD,
           GROUPS: tl.constexpr, N: tl.constexpr, T: tl.constexpr, K: tl.constexpr):
    _evaluate(X, AI, AW, BI, BW, CF, OD, GROUPS, N, T, K)


def upload(p):
    return tuple(torch.as_tensor(a, device='cuda') for a in (
        p.a_index, p.a_weight, p.b_index, p.b_weight, p.coef, p.outputs,
        p.features, p.results))


class FusedExecutor:
    def __init__(self, circuit):
        self.plan = pack(circuit, [])
        self.D = self.plan.dims
        self.tables = upload(self.plan)

    def step(self, x):
        if tuple(x.shape) != (1, self.D):
            raise ValueError('small fused executor requires batch=1')
        _fused[(1,)](x, *self.tables[:6], *self.plan.a_index.shape,
                     num_warps=4, enable_fp_fusion=False)
        return x


@triton.jit
def _machine(CODE, REGS, STATE, PENDING, DIRTY, INPUT, OUTPUT, STATUS, X,
             TABLES, SHAPES: tl.constexpr, FEATURES: tl.constexpr,
             DIMS: tl.constexpr, RESULT_COUNTS: tl.constexpr,
             ENTRY: tl.constexpr, LENGTH: tl.constexpr, SLOTS: tl.constexpr,
             INPUT_LEN: tl.constexpr, CAPACITY: tl.constexpr, LIMIT: tl.constexpr,
             XD: tl.constexpr, SD: tl.constexpr,
             HY=None, HP=None, HC=None, HOUT=None, CONTRACT=None, HFLAG=None, HTOUCHED=None,
             HD: tl.constexpr=0, HR: tl.constexpr=0, HN: tl.constexpr=0,
             TD: tl.constexpr=1, TR: tl.constexpr=1, TN: tl.constexpr=1,
             MEM=None, SHADOW=None, OM: tl.constexpr=0, WIDTH: tl.constexpr=0,
             OB: tl.constexpr=1, WB: tl.constexpr=1):
    pc = ENTRY
    steps = 0
    incoming = 0
    emitted = 0
    status = 0
    active = True
    lanes = tl.arange(0, XD)
    slots = tl.arange(0, SD)
    bits = tl.arange(0, 32)
    while active & (steps < LIMIT):
        if (pc < 0) | (pc >= LENGTH):
            status = 3
            active = False
        else:
            op = tl.load(CODE + pc * 5)
            d = tl.load(CODE + pc * 5 + 1)
            a = tl.load(CODE + pc * 5 + 2)
            b = tl.load(CODE + pc * 5 + 3)
            c = tl.load(CODE + pc * 5 + 4)
            pc += 1
            steps += 1
            for index in tl.static_range(len(SHAPES)):
                if op == index:
                    tl.store(X + lanes, tl.where(lanes == 0, 1., 0.), lanes < DIMS[index])
                    tl.debug_barrier()
                    f = tl.arange(0, 128)
                    fm = f < FEATURES[index]
                    col = tl.load(TABLES[index][6] + f * 3, fm, other=0)
                    operand = tl.load(TABLES[index][6] + f * 3 + 1, fm, other=0)
                    bit = tl.load(TABLES[index][6] + f * 3 + 2, fm, other=0)
                    ref = tl.where(operand == 0, a, tl.where(operand == 1, b, c))
                    value = tl.load(REGS + ref, fm, other=0).to(tl.uint32)
                    tl.store(X + col, ((value >> bit) & 1).to(tl.float32), fm)
                    tl.debug_barrier()
                    _evaluate(X, TABLES[index][0], TABLES[index][1], TABLES[index][2],
                              TABLES[index][3], TABLES[index][4], TABLES[index][5],
                              SHAPES[index][0], SHAPES[index][1], SHAPES[index][2], SHAPES[index][3])
                    cols = tl.load(TABLES[index][7] + bits,
                                   bits < RESULT_COUNTS[index], other=0)
                    values = tl.load(X + cols, bits < RESULT_COUNTS[index], other=0.)
                    valid = tl.sum(((values != 0.) & (values != 1.)).to(tl.int32), 0) == 0
                    result = tl.sum(values.to(tl.int64) << bits, 0).to(tl.int32)
                    tl.store(REGS + d, result)
                    if not valid:
                        status = 5
                        active = False
            if OM > 0:
                objects=tl.arange(0,OB)
                cells=tl.arange(0,WB)
                stride=WIDTH+3
                if op == 111:
                    kind=tl.load(REGS+a)
                    extent=tl.load(REGS+b)
                    kinds=tl.load(SHADOW+objects*stride+1,objects<OM,other=-1)
                    available=(objects<OM)&(kinds==0)
                    if kind==2:
                        # Logical bindings are selected on-device. -1 picks the
                        # first unbound physical direction.
                        bound=tl.load(SHADOW+objects*stride+2,objects<OM,other=-1)
                        directions=tl.arange(0,TN)
                        occupied=tl.sum(((kinds[:,None]==2)&
                                         (bound[:,None]==directions[None,:])).to(tl.int32),0)
                        selected=tl.min(tl.where((directions<HN)&(occupied==0),directions,HN),0)
                        if extent==-1:
                            if selected==HN:
                                available=available & False
                            extent=tl.where(selected<HN,selected,0)
                        elif tl.sum(((kinds==2)&(bound==extent)).to(tl.int32),0)!=0:
                            available=available & False
                    slot=tl.min(tl.where(available,objects,OM),0)
                    if not ((kind==1)&(extent>0)&(extent<=WIDTH) |
                            (kind==2)&(extent>=0)&(extent<HN)):
                        status=11
                        active=False
                    elif slot==OM:
                        status=9
                        active=False
                    else:
                        generation=tl.load(SHADOW+slot*stride)+1
                        if generation>=8388608:
                            status=9
                            active=False
                        else:
                            tl.store(SHADOW+slot*stride,generation)
                            tl.store(SHADOW+slot*stride+1,kind)
                            tl.store(SHADOW+slot*stride+2,extent)
                            tl.store(SHADOW+slot*stride+3+cells,0,cells<WIDTH)
                            tl.store(REGS+d,generation*256+slot)
                elif (op>=112)&(op<=116):
                    href=tl.where(op==113,a,d)
                    handle=tl.load(REGS+href)
                    slot=handle&255
                    generation=handle>>8
                    valid_slot=(slot<OM)&(generation>0)
                    actual=tl.load(SHADOW+slot*stride,valid_slot,other=-1)
                    kind=tl.load(SHADOW+slot*stride+1,valid_slot,other=0)
                    extent=tl.load(SHADOW+slot*stride+2,valid_slot,other=0)
                    if not valid_slot or actual!=generation or kind==0:
                        status=10
                        active=False
                    elif op==112:
                        tl.store(SHADOW+slot*stride+1,0)
                    elif (op==113)|(op==114):
                        cell=tl.load(REGS+tl.where(op==113,b,a))
                        if kind!=1 or cell<0 or cell>=extent:
                            status=11
                            active=False
                        elif op==113:
                            # Newly allocated exact storage reads zero until first commit.
                            old=tl.load(MEM+slot*stride)
                            committed=tl.load(MEM+slot*stride+3+cell)
                            tl.store(REGS+d,tl.where(old==generation,committed,0))
                        else:
                            tl.store(SHADOW+slot*stride+3+cell,tl.load(REGS+b))
                    elif kind!=2:
                        status=11
                        active=False
                    else:
                        # Keep the descriptor index in the decoded operand, not a host register.
                        c=extent
                        op=tl.where(op==115,117,118)
                elif op==119:
                    if HD > 0:
                        j_recall=tl.arange(0,TD)
                        kinds_recall=tl.load(SHADOW+objects*stride+1,objects<OM,0)
                        bindings=tl.load(SHADOW+objects*stride+2,objects<OM,0)
                        live=(objects<OM)&(kinds_recall==2)
                        q_recall=tl.load(HC+(2*HN+1)*HD+j_recall,j_recall<HD,0.)
                        k_recall=tl.load(HC+bindings[:,None]*HD+j_recall[None,:],
                                         live[:,None]&(j_recall[None,:]<HD),0.)
                        score=tl.sum(k_recall*q_recall[None,:],1)
                        best=tl.max(tl.where(live,score,float("-inf")),0)
                        found=tl.min(tl.where(live&(score==best),objects,OM),0)
                        if found==OM:
                            status=10
                            active=False
                        else:
                            gen=tl.load(SHADOW+found*stride)
                            tl.store(REGS+d,gen*256+found)
                    else:
                        status=11
                        active=False
                elif op==102:
                    grid=objects[:,None]*stride+tl.arange(0,WB)[None,:]
                    mask=(objects[:,None]<OM)&(tl.arange(0,WB)[None,:]<stride)
                    tl.store(MEM+grid,tl.load(SHADOW+grid,mask,0),mask)
                elif op==107:
                    grid=objects[:,None]*stride+tl.arange(0,WB)[None,:]
                    mask=(objects[:,None]<OM)&(tl.arange(0,WB)[None,:]<stride)
                    changed=tl.load(MEM+grid,mask,0)!=tl.load(SHADOW+grid,mask,0)
                    if tl.sum(tl.sum(changed.to(tl.int32),0),0)!=0:
                        status=2
            if HD > 0:
                j = tl.arange(0, TD)
                r = tl.arange(0, TR)
                n = tl.arange(0, TN)
                address = r[:, None] * HD + j[None, :]
                mask = (r[:, None] < HR) & (j[None, :] < HD)
                if (op == 108) | (op == 117):
                    idx = tl.where(op==117,c,tl.load(REGS + d))
                    if (idx < 0) | (idx >= HN):
                        status = 6
                        active = False
                    else:
                        dirty_h = tl.load(HFLAG)
                        committed = tl.load(HY+address, mask, 0.)
                        staged = tl.load(HP+address, mask, 0.)
                        current = tl.where(dirty_h != 0, staged, committed)
                        key = tl.load(HC+idx*HD+j,j<HD,0.)
                        direction = tl.load(HC+(HN+idx)*HD+j,j<HD,0.)
                        value = tl.load(CONTRACT+3+idx*HR+r,r<HR,0.)
                        residual = value-tl.sum(current*key[None,:],1)
                        candidate = current+residual[:,None]*direction[None,:]
                        tl.store(HP+address,candidate,mask)
                        tl.store(HFLAG,1)
                        tl.debug_barrier()
                        tl.store(HTOUCHED+idx,1)
                        tl.debug_barrier()
                        protected = tl.load(HC+2*HN*HD+j,j<HD,0.)
                        pe = tl.sum(tl.abs(tl.sum((candidate-committed)*protected[None,:],1)),0)
                        allkeys = tl.load(HC+n[:,None]*HD+j[None,:],
                                           (n[:,None]<HN)&(j[None,:]<HD),0.)
                        drift = tl.sum((candidate-committed)[:,None,:]*allkeys[None,:,:],2)
                        touched = tl.load(HTOUCHED+n,n<HN,other=0)!=0
                        expected = tl.load(CONTRACT+3+n[None,:]*HR+r[:,None],
                                           (n[None,:]<HN)&(r[:,None]<HR),0.)
                        reads = tl.sum(candidate[:,None,:]*allkeys[None,:,:],2)
                        re = tl.max(tl.sum(tl.where(touched[None,:],tl.abs(reads-expected),0.),0),0)
                        ge = tl.sum(tl.sum(tl.abs(tl.where(~touched[None,:],drift,0.)),1),0)
                        if not ((re<=tl.load(CONTRACT)) & (pe<=tl.load(CONTRACT+1)) &
                                (ge<=tl.load(CONTRACT+2))):
                            status = 7
                            active = False
                elif (op == 109) | (op == 118):
                    query_index=tl.where(op==118,c,2*HN+1)
                    query = tl.load(HC+query_index*HD+j,j<HD,0.)
                    data = tl.load(HY+address,mask,0.)
                    tl.store(HOUT+r,tl.sum(data*query[None,:],1),r<HR)
                elif op == 110:
                    row = tl.load(REGS+a)
                    threshold = tl.load(REGS+b).to(tl.float64)
                    if (row<0) | (row>=HR):
                        status=6
                        active=False
                    else:
                        query=tl.load(HC+(2*HN+1)*HD+j,j<HD,0.)
                        vector=tl.load(HY+row*HD+j,j<HD,0.)
                        read=tl.sum(vector*query,0)
                        if (read-read)!=0.:
                            status=8
                            active=False
                        else:
                            tl.store(REGS+d,(read>threshold).to(tl.int32))
                elif op == 102:
                    staged = tl.load(HP+address,mask,0.)
                    tl.store(HY+address,staged,mask & (tl.load(HFLAG)!=0))
                    tl.store(HFLAG,0)
                    tl.store(HTOUCHED+n,0,n<HN)
                elif op == 107:
                    if tl.load(HFLAG)!=0:
                        status=2
            if op == 100:  # READ committed state only
                tl.store(REGS + d, tl.load(STATE + a))
            elif op == 101:
                tl.store(PENDING + d, tl.load(REGS + a))
                tl.store(DIRTY + d, 1)
            elif op == 102:
                dirty = tl.load(DIRTY + slots, slots < SLOTS, other=0)
                values = tl.load(PENDING + slots, slots < SLOTS, other=0)
                tl.store(STATE + slots, values, (slots < SLOTS) & (dirty != 0))
                tl.store(DIRTY + slots, 0, slots < SLOTS)
            elif op == 103:
                pc = tl.where(tl.load(REGS + d) != 0, a, b)
            elif op == 104:
                pc = d
            elif op == 105:
                value = tl.load(INPUT + incoming, incoming < INPUT_LEN, other=-1)
                tl.store(REGS + d, value)
                incoming += (incoming < INPUT_LEN).to(tl.int32)
            elif op == 106:
                if emitted >= CAPACITY:
                    status = 4
                    active = False
                else:
                    tl.store(OUTPUT + emitted, tl.load(REGS + d))
                    emitted += 1
            elif op == 107:
                dirty = tl.load(DIRTY + slots, slots < SLOTS, other=0)
                if tl.sum(dirty, 0) != 0:
                    status = 2
                active = False
            tl.debug_barrier()
    if active:
        status = 1
    tl.store(STATUS, status)
    tl.store(STATUS + 1, emitted)
    tl.store(STATUS + 2, steps)


@lru_cache(maxsize=8)
def prepare(source, device_index):
    # Device identity is part of the key; immutable weights only, no run state.
    program = compile_program(source)
    plans = tuple(packed_alu(op) for op in program.operations)
    tables = tuple(upload(p) for p in plans)
    code = torch.as_tensor(program.code, device='cuda')
    return program, plans, tables, code


def run_persistent(source, limit=10000, input_bytes=b'', metrics=None, hybrid=None, memory=None, session=None, diagnostics=True):
    if limit <= 0:
        raise ValueError('execution budget exhausted')
    p, plans, tables, code = prepare(source, torch.cuda.current_device())
    if session is not None:
        if hybrid is not None or memory is not None or p.slots or np.any(p.code[:,0]==108):
            raise ValueError("session programs use dynamic objects and session-owned buffers")
        if not isinstance(input_bytes,bytes):
            raise ValueError("session input must be bytes")
        memory = session.pool
    regs = torch.as_tensor(p.initial.copy(), device='cuda')
    state = torch.zeros(max(1, p.slots), dtype=torch.int32, device='cuda')
    pending, dirty = torch.zeros_like(state), torch.zeros_like(state)
    incoming = torch.tensor(list(input_bytes) or [0], dtype=torch.int32, device='cuda')
    output = torch.empty(limit, dtype=torch.int32, device='cuda')
    status = torch.empty(3, dtype=torch.int32, device='cuda')
    dims = max((plan.dims for plan in plans), default=1)
    scratch = torch.empty(dims, dtype=torch.float32, device='cuda')
    extra = (None, None, None, None, None, None, None, 0, 0, 0, 1, 1, 1)
    memargs = ()
    uses_memory = bool(np.any(((p.code[:,0]>=111)&(p.code[:,0]<=116))|(p.code[:,0]==119)))
    if uses_memory and memory is None:
        raise ValueError("dynamic instructions require a physical pool")
    if session is None and hybrid is None and np.any(p.code[:,0]>=115):
        raise ValueError("representation access requires a physical bank")
    if memory is not None:
        slots,width=memory
        if not 1<=slots<=32 or not 1<=width<=64:
            raise ValueError("physical pool dimensions out of range")
        mem=(session.objects if session is not None else
             torch.zeros((slots,width+3),dtype=torch.int32,device="cuda"))
        shadow=mem.clone() if session is not None else torch.zeros_like(mem)
        memargs=(mem,shadow,slots,width,triton.next_power_of_2(slots),
                 triton.next_power_of_2(width+3))
    if session is None and hybrid is None and np.any(np.isin(p.code[:,0],(108,109,110))):
        raise ValueError("hybrid instructions require a state bank")
    if hybrid is not None:
        data, descriptors, constraints, count = hybrid
        data, descriptors, constraints = tuple(np.asarray(x,dtype=np.float64)
                                                for x in (data,descriptors,constraints))
        if data.ndim != 2 or not isinstance(count, int):
            raise ValueError("invalid hybrid state dimensions")
        rows, dimension = data.shape
        if (not 1 <= count <= 32 or not 1 <= rows <= 16 or not 1 <= dimension <= 32
            or descriptors.shape != (2*count+2,dimension)
            or constraints.shape != (3+rows*count,)
            or not all(np.isfinite(x).all() for x in (data,descriptors,constraints))
            or np.any(constraints[:3]<0)):
            raise ValueError("invalid hybrid state descriptors or contract")
        upload64=lambda value: torch.tensor(value,dtype=torch.float64,device="cuda")
        bank=upload64(data)
        projection=torch.zeros(rows,dtype=torch.float64,device="cuda")
        extra=(bank,torch.zeros_like(bank),upload64(descriptors),projection,
               upload64(constraints),torch.zeros(1,dtype=torch.int32,device="cuda"),
               torch.zeros(count,dtype=torch.int32,device="cuda"),
               dimension,rows,count,triton.next_power_of_2(dimension),
               triton.next_power_of_2(rows),triton.next_power_of_2(count))
    if session is not None:
        bank=session.bank
        rows,dimension=bank.shape
        descriptors,constraints,count=session.upload_geometry()
        projection=torch.zeros(rows,dtype=torch.float64,device=bank.device)
        extra=(bank,torch.zeros_like(bank),descriptors,projection,constraints,
               torch.zeros(1,dtype=torch.int32,device=bank.device),
               torch.zeros(count,dtype=torch.int32,device=bank.device),
               dimension,rows,count,triton.next_power_of_2(dimension),
               triton.next_power_of_2(rows),triton.next_power_of_2(max(1,count)))
    _machine[(1,)](code, regs, state, pending, dirty, incoming, output, status, scratch,
                    tables, tuple(plan.a_index.shape for plan in plans),
                    tuple(len(plan.features) for plan in plans),
                    tuple(plan.dims for plan in plans), tuple(len(plan.results) for plan in plans),
                    p.entry, len(p.code), p.slots, len(input_bytes), limit, limit,
                    triton.next_power_of_2(dims), triton.next_power_of_2(max(1, p.slots)),
                    *extra, *memargs, num_warps=4, enable_fp_fusion=False)
    error, count, steps = status.tolist()
    if metrics is not None:
        metrics.update(machine_launches=1, branch_readbacks=0, instructions=steps)
    if memory is not None:
        return dict(error=error,objects=mem.tolist() if diagnostics else None,
                    output=output[:count].tolist(),
                    state=bank.tolist() if diagnostics and (hybrid is not None or session is not None) else None,
                    projection=projection.tolist() if hybrid is not None or session is not None else None,
                    branch_readbacks=0,machine_launches=1)
    if hybrid is not None:
        return dict(error=error, integer_state=state[:p.slots].tolist(),
                    state=bank.tolist(), projection=projection.tolist(),
                    output=output[:count].tolist(), branch_readbacks=0, machine_launches=1)
    if error:
        raise ValueError({1: 'execution budget exhausted', 2: 'halt with uncommitted writes',
                          3: 'program counter out of range', 4: 'output capacity exceeded',
                          5: 'weight circuit returned a non-bit'}[error])
    return output[:count].tolist()
