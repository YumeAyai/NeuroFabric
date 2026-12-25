"""GPU-only q35 IR execution on Mesa GL. The host handles framing and I/O."""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import weakref
import torch
from safetensors import safe_open
from lane import FrontCircuit, FrontState, HERE, WEIGHTS, ARTIFACTS

sys.path.insert(0,str(HERE.parent/"gpu"))
from fabric import Fabric


class Register:
    def __init__(self, owner, slot):
        self.owner=weakref.ref(owner)
        self.slot=slot
        self.fresh=True
        self.valid=True
        weakref.finalize(self,owner.free.append,slot)


class SparseCircuit(FrontCircuit):
    """One thread and GL context per instance, up to 64 live conversation caches."""
    def __init__(self,path=WEIGHTS,*,simulation=False):
        torch.nn.Module.__init__(self)
        self.direct=False
        self.thread=threading.get_ident()
        self.free=list(reversed(range(64)))
        with safe_open(ARTIFACTS/"sparse.safetensors","pt") as f:
            self.layout=d=json.loads(f.metadata()["layout"])
            code=f.get_tensor("program")
            if (d["version"]!=1 or d["sha256"]!=hashlib.sha256(Path(path).read_bytes()).hexdigest()
                or code.dtype!=torch.int32 or code.nbytes!=d["program_bytes"]):
                raise ValueError("recompile the sparse program for these weights")
        with safe_open(path,"pt") as f:
            self.desc=json.loads(f.metadata()["layout"])
            for k in ("lookup","lags","vocabulary","prefix","suffix"):
                self.register_buffer(k,f.get_tensor(k))
        with tempfile.TemporaryDirectory() as tmp:
            so=Path(tmp)/"sparse.so"
            subprocess.run(["cc","-std=c11","-O2","-shared","-fPIC","-Wall","-Wextra",
                            str(HERE/"sparse_gl.c"),"-lGL","-o",str(so)],check=True)
            lib=self.lib=ct.CDLL(str(so))
        p,i=ct.c_void_p,ct.c_int
        lib.sp_open.argtypes=[ct.c_char_p,p,i,p,i,p,p]
        lib.sp_run.argtypes=[p,p,i,i,i,i]
        lib.sp_close.restype=None
        self.device_gl=Fabric(simulation=simulation)
        self.info=self.device_gl.info
        try:
            off=(ct.c_int32*4)(d["fields"],d["features"],d["outputs"],d["table"])
            msg=ct.create_string_buffer(8192)
            status=lib.sp_open((HERE/"sparse.comp").read_bytes(),code.data_ptr(),code.numel(),
                               self.lookup.data_ptr(),self.lookup.numel(),off,msg)
            if status:
                raise RuntimeError(("compile GPU program",status,msg.value.decode()))
        except BaseException:
            self.close()
            raise
        self.eval()

    def _check(self):
        if self.device_gl is None or self.thread!=threading.get_ident():
            raise RuntimeError("GL requires the original open context on the same thread")

    def close(self):
        if self.device_gl is not None:
            self._check()
            self.lib.sp_close()
            self.device_gl.__exit__()
            self.device_gl=None

    def new_state(self):
        self._check()
        if not self.free:
            raise RuntimeError("release an unused cache before opening another stream")
        return FrontState(Register(self,self.free.pop()),self.lags.new_zeros(48))

    def forward(self,windows,memory):
        # A None window is an explicit, non-mutating read from read_last().
        # It still passes through nn.Module hooks for accounting.
        self._check()
        if not isinstance(memory,Register) or memory.owner() is not self or not memory.valid:
            raise ValueError("register unusable or belongs to a different executor")
        if windows is None:
            out=torch.empty((1,51),dtype=torch.float32,device="cpu")
            status=self.lib.sp_run(None,out.data_ptr(),1,memory.slot,memory.fresh,False)
            if status:
                memory.valid=False
                raise RuntimeError(("GPU register read failed",status))
            return out
        if windows.device.type!="cpu" or windows.ndim!=2 or windows.shape[1]!=49:
            raise ValueError("expected CPU token windows and this circuit's register")
        ids=windows.to(torch.int32).contiguous()
        out=torch.empty((len(ids),51),dtype=torch.float32,device="cpu")
        for base in range(0,len(ids),16):
            n=min(16,len(ids)-base)
            status=self.lib.sp_run(ids[base:].data_ptr(),out[base:].data_ptr(),
                                  n,memory.slot,memory.fresh,self.direct)
            if status:
                memory.valid=False
                raise RuntimeError(("GPU execution failed",status))
            memory.fresh=False
        return out
