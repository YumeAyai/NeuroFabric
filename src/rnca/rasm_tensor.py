"""Approximate RASM bank: device tensors, named directions and atomic commits."""
from dataclasses import dataclass
import json

import torch


@dataclass(frozen=True)
class Object:
    key: torch.Tensor
    generation: int


class StateBank:
    def __init__(self, rows, dimension, device):
        if min(rows,dimension)<1:
            raise ValueError("invalid state shape")
        self.state=torch.zeros(rows,dimension,dtype=torch.float64,device=device)
        self.objects={}
        self.protected=set()
        self.pending={}
        self.generation=0

    def allocate(self,name,key):
        if name in self.objects or name in self.pending:
            raise ValueError("object already allocated")
        if key.shape!=(self.state.shape[1],) or not torch.isfinite(key).all() or not key.norm()>0:
            raise ValueError("invalid key")
        self.generation+=1
        self.objects[name]=Object(key.clone(),self.generation)

    def free(self,name):
        if name in self.pending:
            raise ValueError("cannot free a pending object")
        del self.objects[name]
        self.protected.discard(name)

    def read(self,name):
        return self.state @ self.objects[name].key

    def write(self,name,value):
        if name in self.protected or value.shape!=(self.state.shape[0],):
            raise ValueError("protected target or wrong value shape")
        obj=self.objects[name]
        self.pending[name]=(obj.generation,value.clone())

    def commit(self,budgets):
        if not self.pending:
            return {}
        if any(name in self.protected or self.objects[name].generation!=generation
               for name,(generation,_) in self.pending.items()):
            raise ValueError("write invalidated before commit")
        names=list(self.pending)
        protection=sorted(self.protected)
        keys=torch.stack([self.objects[name].key for name in names+protection],dim=1)
        target=torch.stack([self.pending[name][1] for name in names],dim=1)
        delta=torch.cat((target-self.state@keys[:,:len(names)],
                         self.state.new_zeros((self.state.shape[0],len(protection)))),dim=1)
        inverse=torch.linalg.pinv(keys)
        candidate=self.state+delta@inverse
        # Recheck actual reads in the execution dtype before publishing any change.
        guard=(candidate-self.state)@keys[:,len(names):]
        remaining=[obj.key for name,obj in self.objects.items() if name not in names]
        collateral=(candidate-self.state)@torch.stack(remaining,dim=1) if remaining else guard
        errors={
            "read_error":torch.linalg.vector_norm(candidate@keys[:,:len(names)]-target),
            "protect_drift":torch.linalg.vector_norm(guard),
            "global_drift":torch.linalg.vector_norm(collateral),
        }
        measured={key:float(value) for key,value in errors.items()}
        if not torch.isfinite(candidate).all() or any(
                not value<=budgets[key] for key,value in measured.items()):
            raise ValueError(f"commit contract rejected: {measured}")
        self.state=candidate
        self.pending.clear()
        return measured


def run_tensor(source,device="cpu"):
    import math
    bank=None
    values={}
    contracts={}
    output=[]
    metrics=[]

    def tensor(value):
        result=torch.as_tensor(value,device=device,dtype=torch.float64)
        if not torch.isfinite(result).all():
            raise ValueError("tensor requires finite numbers")
        return result

    for number,line in enumerate(source.splitlines(),1):
        line=line.split(";",1)[0].strip()
        if not line:
            continue
        op,_,rest=line.partition(" ")
        try:
            if op=="STATE":
                if bank is not None:
                    raise ValueError("only one state bank is supported")
                bank=StateBank(*map(int,rest.split(",")),device)
            elif op=="CONST":
                dest,raw=rest.split(",",1)
                values[dest.strip()]=tensor(json.loads(raw))
            elif op=="CONTRACT":
                name,raw=rest.split(",",1)
                limits=json.loads(raw)
                if (set(limits)!={"read_error","protect_drift","global_drift"} or
                    any(not math.isfinite(x) or x<0 for x in limits.values())):
                    raise ValueError("invalid contract limits")
                contracts[name.strip()]=limits
            elif bank is None:
                raise ValueError("STATE must precede state operations")
            else:
                args=[s.strip() for s in rest.split(",")] if rest else []
                if op=="ALLOC":
                    name,key=args
                    bank.allocate(name,values[key])
                elif op=="FREE":
                    bank.free(*args)
                elif op in ("PROTECT","UNPROTECT"):
                    name,=args
                    bank.objects[name]
                    (bank.protected.add if op=="PROTECT" else bank.protected.discard)(name)
                elif op=="WRITE":
                    name,value=args
                    bank.write(name,values[value])
                elif op=="COMMIT":
                    name,=args
                    metrics.append(bank.commit(contracts[name]))
                elif op=="READ":
                    dest,name=args
                    values[dest]=bank.read(name)
                elif op=="COMPOSE":
                    dest,weights,*names=args
                    matrix=torch.stack([bank.objects[name].key for name in names],dim=1)
                    if values[weights].shape!=(len(names),):
                        raise ValueError("wrong COMPOSE weight shape")
                    values[dest]=matrix@values[weights]
                elif op=="PROJECT":
                    dest,query=args
                    if values[query].shape!=(bank.state.shape[1],):
                        raise ValueError("wrong PROJECT shape")
                    values[dest]=bank.state@values[query]
                elif op=="OUT":
                    name,=args
                    output.append(values[name].tolist())
                elif op in ("VADD","VMUL","DOT","MATMUL","SIM"):
                    dest,a,b=args
                    left,right=values[a],values[b]
                    if op=="MATMUL":
                        if left.ndim!=2 or right.ndim!=2 or left.shape[1]!=right.shape[0]:
                            raise ValueError("MATMUL requires compatible rank-two tensors")
                        values[dest]=left@right
                    else:
                        if left.shape!=right.shape or (op in ("DOT","SIM") and left.ndim!=1):
                            raise ValueError("incompatible tensor shapes")
                        if op=="VADD":
                            values[dest]=left+right
                        elif op=="VMUL":
                            values[dest]=left*right
                        elif op=="DOT":
                            values[dest]=left@right
                        else:
                            scale=left.norm()*right.norm()
                            if not scale>0:
                                raise ValueError("SIM requires nonzero vectors")
                            values[dest]=(left@right)/scale
                elif op in ("GATHER","SCATTER"):
                    dest,source,selection,*payload=args
                    data,raw=values[source],values[selection]
                    if (data.ndim<1 or raw.ndim!=1 or not
                        ((raw==raw.trunc()) & (raw>=0) & (raw<data.shape[0])).all()):
                        raise ValueError("invalid axis-zero indices")
                    indices=raw.to(torch.int64)
                    if op=="GATHER":
                        if payload:
                            raise ValueError("unexpected GATHER payload")
                        values[dest]=data.index_select(0,indices)
                    else:
                        replacement=values[payload[0]] if len(payload)==1 else None
                        if (replacement is None or replacement.shape!=(len(indices),*data.shape[1:])
                            or indices.unique().numel()!=indices.numel()):
                            raise ValueError("invalid SCATTER payload or duplicate index")
                        values[dest]=data.index_copy(0,indices,replacement)
                elif op=="REDUCE.ADD":
                    dest,name=args
                    values[dest]=values[name].sum()
                elif op=="HALT" and not args:
                    if bank.pending:
                        raise ValueError("halt with pending writes")
                    return output,metrics
                else:
                    raise ValueError(f"unsupported tensor instruction {op}")
        except (ValueError,KeyError,RuntimeError,TypeError) as error:
            raise ValueError(f"line {number}: {error}") from error
    raise ValueError("missing HALT")
