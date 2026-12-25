"""Independent CPU control/object VM using the original NumPy weight ALU.
StrictBank is intentionally the same FP64 service used by Metal. Direct expected
state and contract-invariant tests complement differential control verification.
"""
import numpy as np
from metal_backend import StrictBank,compile_program
from metal_plan import read_operands
from rasm import Microcode,ALU_ARITY


class CPUReference:
    def __init__(self,rows=1,dimension=1,slots=32,cells=64,protected=None,query=None,
                 limits=(1e-9,1e-9,1.)):
        self.slots,self.cells=slots,cells
        self.objects=np.zeros((slots,cells+3),np.int32)
        self.bank=StrictBank(rows,dimension,protected if protected is not None else [0.]*dimension,
                             query if query is not None else [0.]*dimension,limits)
        self.microcode=Microcode('cpu')

    def add_direction(self,key,value):
        return self.bank.add_direction(key,value)

    def set_limits(self,limits):
        self.bank.set_limits(limits)

    def snapshot(self):
        return dict(objects=self.objects.tolist(),state=self.bank.state.tolist())

    def execute(self,source,*,input_bytes=b'',limit=10000):
        p=compile_program(source)
        regs=p.initial.copy()
        valid=p.valid.copy()
        state=np.zeros(p.slots,np.int32)
        pending={}
        shadow=self.objects.copy()
        candidate=None
        touched=set()
        projection=np.zeros(self.bank.state.shape[0])
        pc=p.entry
        incoming=iter(input_bytes)
        output=[]
        error=0
        steps=0
        halted=False
        while steps<limit:
            if not 0<=pc<len(p.code):
                error=3
                break
            op,d,a,b,c=map(int,p.code[pc])
            pc+=1
            steps+=1
            if any(not valid[ref] for ref in read_operands((op,d,a,b,c),p)):
                error=12
                break
            if op<100 or op in (100,105,110,111,113,119):
                valid[d]=1
            if op<100:
                name=p.operations[op]
                refs=(a,b,c)[:ALU_ARITY[name]]
                regs[d]=self.microcode.run(name,*(int(regs[i]) for i in refs))
            elif op==100:
                regs[d]=state[a]
            elif op==101:
                pending[d]=regs[a]
            elif op==102:
                for slot,value in pending.items():
                    state[slot]=value
                pending.clear()
                self.objects=shadow.copy()
                if candidate is not None:
                    self.bank.state=candidate
                candidate=None
                touched.clear()
            elif op==103:
                pc=a if regs[d] else b
            elif op==104:
                pc=d
            elif op==105:
                regs[d]=next(incoming,-1)
            elif op==106:
                output.append(int(regs[d]))
            elif op==107:
                error=2 if pending or candidate is not None or not np.array_equal(shadow,self.objects) else 0
                halted=True
                break
            elif op==111:
                kind,extent=int(regs[a]),int(regs[b])
                if kind==2 and extent==-1:
                    used={int(row[2]) for row in shadow if row[1]==2}
                    extent=next((i for i in range(len(self.bank.keys)) if i not in used),-1)
                    if extent==-1:
                        error=9
                        break
                if not ((kind==1 and 0<extent<=self.cells) or (kind==2 and 0<=extent<len(self.bank.keys))):
                    error=11
                    break
                if kind==2 and any(row[1]==2 and row[2]==extent for row in shadow):
                    error=9
                    break
                slot=next((i for i,row in enumerate(shadow) if row[1]==0 and row[0]<8388607),None)
                if slot is None:
                    error=9
                    break
                generation=int(shadow[slot,0])+1
                shadow[slot]=0
                shadow[slot,:3]=[generation,kind,extent]
                regs[d]=generation*256+slot
            elif 112<=op<=116:
                handle=int(regs[a if op==113 else d])
                slot=handle&255
                generation=handle>>8
                if handle<=0 or slot>=self.slots or generation<=0 or shadow[slot,0]!=generation or shadow[slot,1]==0:
                    error=10
                    break
                kind,extent=map(int,shadow[slot,1:3])
                if op==112:
                    shadow[slot,1]=0
                elif op in (113,114):
                    cell=int(regs[b if op==113 else a])
                    if kind!=1 or not 0<=cell<extent:
                        error=11
                        break
                    if op==113:
                        regs[d]=self.objects[slot,3+cell] if self.objects[slot,0]==generation else 0
                    else:
                        shadow[slot,3+cell]=regs[b]
                elif kind!=2:
                    error=11
                    break
                elif op==115:
                    current=self.bank.state if candidate is None else candidate
                    candidate,error=self.bank.candidate(current,touched,extent)
                    if error:
                        break
                    touched.add(extent)
                else:
                    projection=self.bank.state@self.bank.keys[extent]
            elif op==119:
                live=[i for i,row in enumerate(shadow) if row[1]==2]
                if not live:
                    error=10
                    break
                best=max(live,key=lambda i:float(self.bank.keys[shadow[i,2]]@self.bank.query))
                regs[d]=int(shadow[best,0])*256+best
            elif op==108:
                index=int(regs[d])
                current=self.bank.state if candidate is None else candidate
                candidate,error=self.bank.candidate(current,touched,index)
                if error:
                    break
                touched.add(index)
            elif op==109:
                projection=self.bank.state@self.bank.query
            elif op==110:
                row=int(regs[a])
                if not 0<=row<len(projection):
                    error=6
                    break
                value=float(self.bank.state[row]@self.bank.query)
                if not np.isfinite(value):
                    error=8
                    break
                regs[d]=int(value>int(regs[b]))
            else:
                error=11
                break
        if not error and not halted:
            error=1
        return dict(error=error,output=output,projection=projection.tolist(),
                    instructions=steps,integer_state=state.tolist())
