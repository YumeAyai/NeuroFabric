"""P3 text adapter. The GPU receives every valid expression, including fractions."""
import argparse
from pathlib import Path
import sys

from fabric import Fabric, ROOT
from src.circuit import Text


class GPUBridge:
    def __init__(self,device,control="c",tokenizer=None):
        self.t=Text(tokenizer or ROOT/"work/qwen-base/tokenizer.json")
        self.device=device
        self.control=control

    def encode(self,expr):
        return self.t.encode("<tool_call>\n<function=calc>\n<parameter=expression>\n"
                             +expr+"\n</parameter>\n</function>\n</tool_call>")

    def capture(self,ids):
        # Same row limit and first-parameter extraction as the P3 calc firmware.
        if (not ids or ids[0]!=self.t.TCO or ids[-1]!=self.t.TCC or
                any(q in (self.t.TCO,self.t.TCC) for q in ids[1:-1])):
            return None,"error"
        raw=bytearray()
        gt=0
        for i,q in enumerate(ids[1:-1],1):
            if i>80:
                return None,"error (too long: split it)"
            row=self.t.row_bytes(q).split(b"\0",1)[0]
            if not row:
                break
            for b in row:
                if gt<2:
                    gt+=int(b==62)
                elif b==60:
                    return raw.decode("ascii",errors="replace"),None
                elif b!=10 and len(raw)<255:
                    raw.append(b)
        if len(ids)-2>=80:
            return None,"error (too long: split it)"
        return (raw.decode("ascii",errors="replace"),None) if gt==2 else (None,"error")

    def echo(self,value):
        # Individual P3 character IDs, including the HALT newline.
        return [self.t.printable[x] for x in
                (10,256,10,*value.encode("ascii"),10,257,10,258,10,10,259,10,10)]

    def dispatch(self,frames):
        pairs=[self.capture(ids) for ids in frames]
        expressions=[e for e,err in pairs if err is None]
        answers=iter(self.device.run(expressions,self.control))
        return [self.echo(err if err is not None else next(answers)) for _,err in pairs]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("expressions",nargs="*",default=["12*34+56*78","1/3+1/6","2**100"])
    p.add_argument("--tokenizer",type=Path)
    p.add_argument("--control",choices=["c"],default="c")
    p.add_argument("--simulate",action="store_true")
    args=p.parse_args()
    with Fabric(args.simulate) as device:
        session=GPUBridge(device,args.control,args.tokenizer)
        replies=session.dispatch([session.encode(e) for e in args.expressions])
        print(device.info,device.stats)
        for reply in replies:
            print(session.t.decode_bytes(reply).decode(),end="")
