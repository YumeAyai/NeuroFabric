"""Differential tests of the compiled front block, without the language tower."""
from collections import Counter
import json
import random
import torch
from tokenizers import Tokenizer
from front import BASE,HERE,FrontCircuit
from lane import RECORDS
from protocol import SAMPLE,call,reply


def samples(t):
    def case(expr):
        return t.encode(call(expr),add_special_tokens=False).ids
    rng=random.Random(7)
    for op in "*+-":
        for a in range(1,13):
            for b in range(1,13):
                x=rng.randrange(10**(a-1),10**a)
                y=rng.randrange(10**(b-1),10**b)
                value={"*":x*y,"+":x+y,"-":x-y}[op]
                yield "widths",case(f"{x}{op}{y}"),str(value)
    for expr,value in [(SAMPLE,"121932631136585886175176"),("999999999999*999999999999",
                     "999999999998000000000001"),("999999999999+1","1000000000000"),
                     ("2-999999999999","-999999999997"),("0*1","0"),("000-000","0"),
                     ("100000000000-1","99999999999"),("00001+002","3"),("0-77","-77")]:
        yield "edge",case(expr),value
    for expr in ["12/7","2**4","1/0","3 + 4","gcd(12,7)","(-1)*2","1+2+3","1.2*4",
                 "9"*100,"1-","", "1234567890123*4","1*"+"0"*13, "2*3\n4"]:
        yield "fallback",case(expr),None
    for j in range(1,len(case(SAMPLE))-1):
        ids=case(SAMPLE)
        ids[j]=t.encode("?",add_special_tokens=False).ids[0]
        yield "mutated",ids,None
    yield "recovery",case("7*8"),"56"


@torch.inference_mode()
def check(f=None):
    t=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    standalone=f is None
    if standalone:
        f=FrontCircuit()
    state=f.new_state()
    assert f.read_last(state) is None
    stream=[]; expected=[]; requests=[]; groups=Counter()
    for kind,frame,value in samples(t):
        groups[kind]+=1
        stream.extend(frame)
        expected.extend([-1]*len(frame))
        if value is None:
            requests.append(len(stream)-1)
        else:
            response=reply(t,value)
            expected[-1:]=response+[-1]
            stream.extend(response)
    pred=[]; fallback=[]
    width=2543
    for off in range(0,len(stream),width):
        p,m=f.consume(torch.tensor(stream[off:off+width]),state)
        pred.extend(p.tolist())
        fallback.extend([off+i for i in m.nonzero().flatten().tolist()])
        print("positions",len(pred),flush=True)
    assert pred==expected,[(i,x,y) for i,(x,y) in enumerate(zip(pred,expected)) if x!=y][:8]
    assert fallback==requests and state.pending is None
    assert f.read_last(state).tolist()==reply(t,"56")
    assert f.read_last(f.new_state()) is None
    other=f.new_state()
    ids=t.encode(call("1-9"),add_special_tokens=False).ids
    for q in ids:
        p,_=f.consume(torch.tensor([q]),other)
    assert p[-1]==reply(t,"-8")[0]
    p,_=f.consume(torch.tensor([0,0,0]),other)
    assert p.eq(-1).all() and other.pending is None
    assert f.read_last(other).tolist()==reply(t,"-8")
    assert f.read_last(state).tolist()==reply(t,"56")
    result=dict(cases=sum(groups.values()),groups=groups,positions=len(stream),chunk_size=width,
                accepted=state.accepted,requested=len(requests),checks=sum(i>=0 for i in expected),
                differences=0,isolated_sessions=True,cancellation=True,
                current=f.desc)
    print(result)
    if standalone:
        (RECORDS/"cases.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    check()
