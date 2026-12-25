"""RNCA Metal weight machine; strict continuous state is serviced in CPU FP64.

Integer program counter, object table, shadow payload and ALU circuits live on
MPS. A single threadgroup executes until HALT/trap or an explicit FP64 service.
"""
from functools import lru_cache
import os
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
DEFAULT_SOURCE=(HERE.parent if (HERE.parent/'rasm.py').is_file() else
                HERE.parents[1])
SOURCE=Path(os.environ.get('RNCA_SOURCE',DEFAULT_SOURCE))
if str(SOURCE) not in sys.path:
    sys.path.insert(0,str(SOURCE))
from metal_plan import compile_program
from rasm import compile_circuit, ir


ENGINE_CONFIG={
    'baseline':(32,0,False), 'wide':(128,0,False),
    'wide256':(256,0,False), 'wide512':(512,0,False),
    'shared':(32,0,True), 'sharedwide':(128,0,True),
    'cooperative':(128,32,False), 'coop8':(128,8,False),
    'coop16':(128,16,False), 'coop16x256':(256,16,False),
    'coop16x512':(512,16,False), 'shared8':(128,8,True),
    'optimized':(512,16,False),
}


@lru_cache(maxsize=16)
def library(engine="optimized",shared=True):
    if not torch.backends.mps.is_available():
        raise RuntimeError('actual MPS device required')
    if engine not in ENGINE_CONFIG:
        raise ValueError('unknown Metal engine')
    threads,lanes,use_shared=ENGINE_CONFIG[engine]
    filename='baseline_runtime.metal' if engine=='baseline' or engine.startswith('wide') else 'runtime.metal'
    prefix=f"#define SHARED_RESIDUAL {int(shared and use_shared)}\n"
    prefix+=f"#define COOPERATIVE_TERMS {int(lanes!=0)}\n"
    prefix+=f"#define NODE_LANES {lanes or 1}\n#define WORKGROUP_THREADS {threads}\n"
    return torch.mps.compile_shader(prefix+Path(__file__).with_name(filename).read_text())


def pack_operations(operations):
    data=[0]*(8*len(operations))
    weights=[]
    maxdims=1
    def reserve(n):
        offset=len(data)
        data.extend([0]*n)
        return offset
    def append(values):
        offset=len(data)
        data.extend(map(int,values))
        return offset
    def weight(value):
        offset=len(weights)
        weights.append(float(value))
        return offset
    def expr(expression):
        values=[]
        for column,value in expression.terms.items():
            values.extend([column,weight(value)])
        return append(values),len(values)//2
    for opid,op in enumerate(operations):
        graph,results=compile_circuit(op)
        if any(not isinstance(node,ir.FFN) for node in graph.nodes):
            raise ValueError('Metal supports FFN weight graphs only')
        levels=sorted({node.level for node in graph.nodes})
        lo=reserve(2*len(levels))
        for index,level in enumerate(levels):
            nodes=[node for node in graph.nodes if node.level==level]
            if any(len(node.terms)>64 for node in nodes):
                raise ValueError("Metal cooperative tile requires at most 64 terms per node")
            if len({node.out for node in nodes})!=len(nodes):
                raise ValueError('same-level output collisions unsupported')
            no=reserve(3*len(nodes))
            data[lo+2*index:lo+2*index+2]=[no,len(nodes)]
            for n,node in enumerate(nodes):
                to=reserve(5*len(node.terms))
                data[no+3*n:no+3*n+3]=[to,len(node.terms),node.out]
                for t,(coef,a,b) in enumerate(node.terms):
                    ao,na=expr(a)
                    bo,nb=expr(b)
                    data[to+5*t:to+5*t+5]=[ao,na,bo,nb,weight(coef)]
        features=[]
        for column in graph.token_fns:
            operand,bit=graph.dims[column].name.removeprefix('operand').split('.')
            features.extend([column,int(operand),int(bit)])
        fo=append(features)
        ro=append(results)
        data[8*opid:8*opid+8]=[len(graph.dims),len(levels),lo,fo,len(features)//3,ro,len(results),len(features)//32//3]
        maxdims=max(maxdims,len(graph.dims))
    return np.asarray(data or [0],np.int32),np.asarray(weights or [0],np.float32),maxdims


@lru_cache(maxsize=32)
def prepare(source):
    program=compile_program(source)
    meta,weights,dims=pack_operations(program.operations)
    return (program,torch.tensor(program.code,device='mps'),
            torch.tensor(meta,device='mps'),torch.tensor(weights,device='mps'),dims)


class StrictBank:
    """FP64 committed matrix and transaction candidate; no precision relaxation."""
    def __init__(self,rows,dimension,protected,query,limits):
        self.state=np.zeros((rows,dimension),np.float64)
        self.protected=self.vector(protected,dimension)
        self.query=self.vector(query,dimension)
        self.set_limits(limits)
        self.keys=[]
        self.directions=[]
        self.values=[]

    @staticmethod
    def vector(value,n):
        out=np.array(value,np.float64,copy=True)
        if out.shape!=(n,) or not np.isfinite(out).all():
            raise ValueError('invalid FP64 vector')
        return out

    def set_limits(self,limits):
        out=self.vector(limits,3)
        if np.any(out<0):
            raise ValueError('negative contract budget')
        self.limits=out

    def add_direction(self,key,value):
        if len(self.keys)>=32:
            raise ValueError('direction catalog exhausted')
        rows,dimension=self.state.shape
        key=self.vector(key,dimension)
        value=self.vector(value,rows)
        norm=np.linalg.norm(key)
        if not np.isfinite(norm) or norm==0:
            raise ValueError('invalid key norm')
        length=self.protected@self.protected
        direction=key-self.protected*((key@self.protected)/length) if length else key.copy()
        denominator=float(direction@key)
        if not np.isfinite(denominator) or denominator<=1e-12*norm**2:
            raise ValueError('key cannot be written under protection')
        self.keys.append(key)
        self.directions.append(direction/denominator)
        self.values.append(value)
        return len(self.keys)-1

    def candidate(self,current,touched,index):
        if not 0<=index<len(self.keys):
            return None,6
        key=self.keys[index]
        candidate=current+np.outer(self.values[index]-current@key,self.directions[index])
        keys=np.column_stack(self.keys)
        targets=np.column_stack(self.values)
        selected=set(touched)|{index}
        indices=sorted(selected)
        other=[i for i in range(len(self.keys)) if i not in selected]
        reads=np.max(np.sum(np.abs(candidate@keys[:,indices]-targets[:,indices]),axis=0))
        drift=candidate-self.state
        protect=np.abs(drift@self.protected).sum()
        collateral=np.abs(drift@keys[:,other]).sum() if other else 0.
        errors=np.array([reads,protect,collateral])
        if not np.isfinite(candidate).all() or not np.isfinite(errors).all() or np.any(errors>self.limits):
            return None,7
        return candidate,0

    def recall_ranks(self):
        scores=[float(key@self.query) for key in self.keys]
        if not np.isfinite(scores).all():
            raise ValueError('nonfinite recall score')
        unique=sorted(set(scores))
        return [unique.index(score) for score in scores]


class Session:
    def __init__(self,rows=1,dimension=1,slots=32,cells=64,protected=None,query=None,
                 limits=(1e-9,1e-9,1.),engine="optimized"):
        if not (1<=rows<=16 and 1<=dimension<=32 and 1<=slots<=32 and 1<=cells<=64):
            raise ValueError('invalid physical pool capacity')
        if engine not in ENGINE_CONFIG:
            raise ValueError('unknown Metal engine')
        self.engine=engine
        self.bank=StrictBank(rows,dimension,protected if protected is not None else [0.]*dimension,
                             query if query is not None else [0.]*dimension,limits)
        self.slots,self.cells=slots,cells
        self.objects=torch.zeros((slots,cells+3),dtype=torch.int32,device='mps')
        self._lock=Lock()
        self._ranks=None

    def add_direction(self,key,value):
        with self._lock:
            result=self.bank.add_direction(key,value)
            self._ranks=None
            return result

    def set_limits(self,limits):
        with self._lock:
            self.bank.set_limits(limits)

    def snapshot(self):
        with self._lock:
            return dict(objects=self.objects.cpu().tolist(),state=self.bank.state.tolist())

    def execute(self,source,*,input_bytes=b'',limit=10000,metrics=None,profile=False):
        if not isinstance(source,str) or not isinstance(input_bytes,bytes):
            raise ValueError('execute expects RASM text and byte input')
        if type(limit) is not int or not 1<=limit<=1_000_000:
            raise ValueError('invalid execution budget')
        with self._lock,torch.inference_mode():
            return self._execute(source,input_bytes,limit,metrics,profile)

    def _execute(self,source,input_bytes,limit,metrics,profile):
        program,code,meta,weights,dims=prepare(source)
        shader=library(self.engine,shared=dims<=6912)
        threads=ENGINE_CONFIG[self.engine][0]
        regs=torch.tensor(program.initial if len(program.initial) else [0],device='mps')
        valid=torch.tensor(program.valid if len(program.valid) else [0],device='mps')
        state=torch.zeros(max(1,program.slots),device='mps',dtype=torch.int32)
        pending=torch.zeros_like(state)
        dirty=torch.zeros_like(state)
        shadow=self.objects.clone()
        incoming=torch.tensor(list(input_bytes) or [0],device='mps',dtype=torch.int32)
        output=torch.empty(limit,device='mps',dtype=torch.int32)
        ctx_values=[program.entry,0,0,0,0,0,0,0,0,0,0,0,0]
        ctx=torch.tensor(ctx_values,device='mps',dtype=torch.int32)
        scratch=torch.empty(dims,device='mps',dtype=torch.float32)
        config=torch.tensor([len(program.code),limit,len(input_bytes),limit,program.slots,
                             self.slots,self.cells,len(self.bank.keys)],device='mps',dtype=torch.int32)
        if self._ranks is None:
            self._ranks=torch.tensor(self.bank.recall_ranks() or [0],device='mps',dtype=torch.int32)
        candidate=None
        touched=set()
        projection=np.zeros(self.bank.state.shape[0],np.float64)
        launches=0
        services=0
        cpu_service_seconds=0.
        gpu_event_ms=0.
        while True:
            if profile:
                begin=torch.mps.Event(enable_timing=True)
                end=torch.mps.Event(enable_timing=True)
                begin.record()
            shader.machine(code,meta,weights,regs,state,pending,dirty,self.objects,shadow,
                           incoming,output,ctx,scratch,config,self._ranks,valid,threads=threads,group_size=threads)
            if profile:
                end.record()
            launches+=1
            values=ctx.cpu().tolist()
            if profile:
                gpu_event_ms+=begin.elapsed_time(end)
            if values[9]:
                break
            service,index=values[5],values[6]
            services+=1
            start=perf_counter()
            error=0
            if service in (108,115):
                current=self.bank.state if candidate is None else candidate
                new,error=self.bank.candidate(current,touched,index)
                if not error:
                    candidate=new
                    touched.add(index)
                    values[12]=1
            elif service==102:
                # Device COMMIT has completed and the session lock excludes observers.
                # Each candidate was checked before the GPU was allowed to resume.
                if candidate is not None:
                    self.bank.state=candidate
                candidate=None
                touched.clear()
            elif service in (109,116):
                if service==116 and not 0<=index<len(self.bank.keys):
                    error=6
                else:
                    query=self.bank.query if service==109 else self.bank.keys[index]
                    projection=self.bank.state@query
            elif service==110:
                if not 0<=index<len(projection):
                    error=6
                else:
                    value=float(self.bank.state[index]@self.bank.query)
                    if not np.isfinite(value):
                        error=8
                    else:
                        values[7]=int(value>values[7])
                        values[10]=110
            else:
                raise RuntimeError(f'unknown Metal service {service}')
            cpu_service_seconds+=perf_counter()-start
            if error:
                values[4]=error
                values[9]=1
                break
            values[5]=0
            ctx.copy_(torch.tensor(values,dtype=torch.int32,device='mps'))
        result=dict(error=values[4],output=output[:values[3]].cpu().tolist(),
                    projection=projection.tolist(),machine_launches=launches,
                    fp64_services=services,branch_readbacks=0,instructions=values[1],
                    cpu_fp64_seconds=cpu_service_seconds,
                    integer_state=state[:program.slots].cpu().tolist(),engine=self.engine,gpu_event_ms=gpu_event_ms if profile else None)
        if metrics is not None:
            metrics.update({key:result[key] for key in ('machine_launches','fp64_services',
                'branch_readbacks','instructions','cpu_fp64_seconds','gpu_event_ms')})
        return result


def run(source,*,input_bytes=b'',limit=10000,metrics=None):
    return Session(slots=1,cells=1).execute(source,input_bytes=input_bytes,limit=limit,metrics=metrics)
