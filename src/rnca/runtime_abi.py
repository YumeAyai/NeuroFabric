"""RNCA v0.1 single-owner, device-resident dynamic-state session."""
from threading import Lock

import numpy as np
import torch

from fused_gpu import run_persistent

ABI_VERSION = 1


class Session:
    def __init__(self, rows, dimension, slots, cells, protected, query,
                 limits=(1e-9, 1e-9, 1.0)):
        if not (1 <= rows <= 16 and 1 <= dimension <= 32
                and 1 <= slots <= 32 and 1 <= cells <= 64):
            raise ValueError("invalid physical pool capacity")
        self.device=torch.device("cuda",torch.cuda.current_device())
        self.pool=(slots,cells)
        self.protected=self._vector(protected,dimension)
        self.query=self._vector(query,dimension)
        self.limits=self._vector(limits,3)
        if np.any(self.limits<0):
            raise ValueError("negative contract budget")
        self.bank=torch.zeros((rows,dimension),dtype=torch.float64,device=self.device)
        self.objects=torch.zeros((slots,cells+3),dtype=torch.int32,device=self.device)
        self._keys=[]
        self._directions=[]
        self._values=[]
        self._lock=Lock()
        self._uploads=None

    @staticmethod
    def _vector(value,size):
        result=np.array(value,dtype=np.float64,copy=True)
        if result.shape!=(size,) or not np.isfinite(result).all():
            raise ValueError("invalid ABI vector")
        return result

    def add_direction(self,key,value):
        """Append physical geometry; ALLOC still creates the logical object on GPU."""
        with self._lock:
            if len(self._keys)>=32:
                raise ValueError("direction catalog exhausted")
            rows,dimension=self.bank.shape
            key=self._vector(key,dimension)
            value=self._vector(value,rows)
            norm=np.linalg.norm(key)
            if not np.isfinite(norm) or norm==0:
                raise ValueError("invalid key norm")
            protected=self.protected
            length=protected@protected
            orthogonal=key-protected*((key@protected)/length) if length else key
            denominator=float(orthogonal@key)
            if not np.isfinite(denominator) or denominator<=1e-12*norm**2:
                raise ValueError("key cannot be written under protection")
            self._keys.append(key)
            self._directions.append(orthogonal/denominator)
            self._values.append(value)
            self._uploads=None
            return len(self._keys)-1

    def set_limits(self,limits):
        with self._lock:
            limits=self._vector(limits,3)
            if np.any(limits<0):
                raise ValueError("negative contract budget")
            self.limits=limits
            self._uploads=None

    def upload_geometry(self):
        if self._uploads is None:
            descriptors=np.stack([*self._keys,*self._directions,self.protected,self.query])
            constraints=np.concatenate([self.limits,*self._values])
            self._uploads=(torch.from_numpy(descriptors).to(self.device),
                           torch.from_numpy(constraints).to(self.device),len(self._keys))
        return self._uploads

    def execute(self,source,*,input_bytes=b"",limit=10000):
        if not isinstance(source,str) or not isinstance(input_bytes,bytes):
            raise ValueError("execute expects RASM text and raw input bytes")
        if not 1<=limit<=1_000_000:
            raise ValueError("invalid execution budget")
        with self._lock,torch.cuda.device(self.device):
            return run_persistent(source,limit,input_bytes,session=self,diagnostics=False)

    def snapshot(self):
        """Explicit diagnostic readback outside program execution."""
        with self._lock:
            return dict(objects=self.objects.tolist(),state=self.bank.tolist())
