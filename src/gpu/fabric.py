"""Batch calculator with native C or RV32 control, GPU-only numeric evaluation."""
import argparse
import ctypes as ct
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
U = ct.c_uint32
I = ct.c_int32
WORD_OPS = {op:i+256 for i,op in enumerate((
    "ADD SUB SLL SRL SRA SLT SLTU XOR OR AND MUL MULH MULHSU MULHU DIV DIVU REM REMU "
    "SH1ADD SH2ADD SH3ADD BEQ BNE BGE BGEU").split())}
for immediate in "ADD SLL SRL SRA SLT XOR OR AND".split():
    WORD_OPS[immediate+"I"]=WORD_OPS[immediate]
WORD_OPS.update(SLTIU=WORD_OPS["SLTU"], BLT=WORD_OPS["SLT"], BLTU=WORD_OPS["SLTU"])


class Node(ct.Structure):
    _fields_ = [(k,U) for k in ("op","a","b","depth")]


class Plan(ct.Structure):
    _fields_ = [("n",U),("root",U),("nodes",Node*255)]


def format_result(record):
    def coefficient(part):
        n,neg,scale,err=part[17:]
        if not (0<=n<=16 and neg in (0,1) and 0<=scale<=62 and err==0
                and all(0<=x<10000 for x in part[:n]) and (not n or part[n-1])):
            raise ArithmeticError("invalid device register")
        digits="".join(f"{x:04d}" for x in reversed(part[:n])).lstrip("0") or "0"
        if scale:
            digits=digits.zfill(scale+1)
            digits=(digits[:-scale]+"."+digits[-scale:]).rstrip("0").rstrip(".")
        return ("-" if neg else "")+digits
    if record[20]==1:
        return "error"
    num=coefficient(record[:21])
    den=coefficient(record[21:])
    if den=="0":
        raise ArithmeticError("missing GPU result")
    return num if den=="1" else num+"/"+den


class Fabric:
    """One GL context per thread. GPU hardware is mandatory unless simulation is explicit."""
    def __init__(self, simulation=False):
        if simulation:
            os.environ["LIBGL_ALWAYS_SOFTWARE"]="1"
        with TemporaryDirectory() as tmp:
            so=Path(tmp)/"device.so"
            subprocess.run(["cc","-std=c11","-Wall","-Wextra","-O2","-shared","-fPIC",
                            str(HERE/"device.c"),str(HERE/"rv_gl.c"),str(HERE/"plan.c"),"-lEGL","-lGL","-o",str(so)],
                           check=True)
            self.lib=ct.CDLL(str(so))
        lib=self.lib
        lib.nf_info.restype=ct.c_char_p
        lib.nf_open.argtypes=[ct.c_char_p,ct.c_int]
        lib.nf_plan.argtypes=[ct.c_char_p,ct.POINTER(Plan)]
        lib.nf_dispatch.argtypes=[ct.POINTER(U),U,ct.POINTER(U),U,ct.POINTER(U),U,U,ct.POINTER(I)]
        status=lib.nf_open((HERE/"calc.comp").read_bytes(),int(simulation))
        self.info=lib.nf_info().decode()
        if status:
            lib.nf_close()
            raise RuntimeError(self.info)
        self.elf=None
        self.simulation=simulation

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.lib.nf_close()

    def block_executor(self):
        if not hasattr(self,"_executor"):
            from rv_block import Executor
            self._executor=Executor(self)
        return self._executor

    def words(self, tasks):
        """Batch of (RV mnemonic, source1, source2 or expanded immediate)."""
        n=len(tasks)
        if not n:
            return []
        if n>65535:
            raise ValueError("word batch exceeds 65535 nodes")
        jobs=[w for i,(op,x,y) in enumerate(tasks) for w in (WORD_OPS[op],x,y,i)]
        out=(U*(42*n))()
        error=self.lib.nf_dispatch((U*len(jobs))(*jobs),n,(U*1)(0),1,(U*1)(n),1,n,
                                   ct.cast(out,ct.POINTER(I)))
        if error or any(out[i*42+20]!=77 for i in range(n)):
            raise RuntimeError(("GPU word dispatch failed",error))
        return list(out[::42])

    def plan(self,raw,control):
        if not 0<len(raw)<=255 or b"\0" in raw:
            return None
        if control=="c":
            p=Plan()
            if self.lib.nf_plan(raw,ct.byref(p)):
                return None
        else:
            raise ValueError(f"unsupported control {control!r}: the release build keeps only native C control (RV32 paths live in the dev tree)")
        if not 1<=p.n<=255 or p.root!=p.n-1:
            raise ValueError("corrupt plan")
        out=[]
        for i,x in enumerate(p.nodes[:p.n]):
            if x.op==ord("L"):
                if x.a+x.b>len(raw) or x.depth!=0 or not x.b:
                    raise ValueError("literal bounds")
            elif (x.a>=i or x.b>=i or chr(x.op) not in "+-*/%f^gn" or
                  x.depth!=max(out[x.a][3],out[x.b][3])+1):
                raise ValueError("invalid task dependency")
            out.append((x.op,x.a,x.b,x.depth))
        return out

    def run(self,expressions,control="c",check_plans=False):
        # Assign all roots to a contiguous output region for one readback.
        valid=[]
        rv_counts=dict(blocks=0,dispatches=0,instructions=0)
        results=["error"]*len(expressions)
        for i,expr in enumerate(expressions):
            raw=expr.encode()
            plan=self.plan(raw,control)
            if control=="rv-block" and 0<len(raw)<=255 and b"\0" not in raw:
                for field in rv_counts:
                    rv_counts[field]+=self.last_control[field]
            if check_plans and plan!=self.plan(raw,"rv" if control=="c" else "c"):
                raise AssertionError(("C/RV mismatch",expr))
            if plan is not None:
                valid.append((i,raw,plan))
        levels=defaultdict(list)
        text=bytearray()
        cursor=len(valid)
        for root,(_,raw,plan) in enumerate(valid):
            slots=list(range(cursor,cursor+len(plan)-1))+[root]
            cursor+=len(plan)-1
            for j,(op,a,b,depth) in enumerate(plan):
                if op==ord("L"):
                    a+=len(text)
                else:
                    a,b=slots[a],slots[b]
                levels[depth].extend([op,a,b,slots[j]])
            text.extend(raw)
        counts=[len(levels[i])//4 for i in range(len(levels))]
        self.stats=dict(control=control,expressions=len(results),parse_rejected=len(results)-len(valid),
                        gpu_tasks=cursor,widths=counts,dispatches=len(counts),
                        output_bytes=len(valid)*168)
        if control=="rv-block":
            self.stats["rv_control"]=rv_counts
        if not valid:
            return results
        if cursor>65535:
            raise ValueError("batch exceeds 65535 nodes")
        jobs=[x for i in range(len(counts)) for x in levels[i]]
        assert len(jobs)==cursor*4
        out=(I*(42*len(valid)))()
        error=self.lib.nf_dispatch((U*len(jobs))(*jobs),cursor,(U*len(text))(*text),len(text),
                                   (U*len(counts))(*counts),len(counts),len(valid),out)
        if error:
            raise RuntimeError(("GPU dispatch failed",error))
        for index,(i,_,_) in enumerate(valid):
            results[i]=format_result(out[index*42:index*42+42])
        return results


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("expressions",nargs="*",default=["123456789012*987654321098",
                        "12*34+56*78","1/3+1/6","1.25*0.4","-7%3","gcd(210,84)","2**100","1/0"])
    parser.add_argument("--control",choices=["c","rv","rv-block"],default="c")
    parser.add_argument("--simulate",action="store_true")
    args=parser.parse_args()
    with Fabric(args.simulate) as dev:
        print(dev.info,flush=True)
        results=dev.run(args.expressions,args.control)
        for expr,val in zip(args.expressions,results):
            print(expr,"=",val)
        print(json.dumps(dev.stats))
