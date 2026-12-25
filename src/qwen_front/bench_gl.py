"""Hardware-only differential and latency tests. No text tower is timed here."""
import json
import hashlib
from time import perf_counter_ns
import random
from statistics import median
import torch
from tokenizers import Tokenizer
from check_front import check, samples
from front import BASE, HERE, FrontCircuit
from lane import ARTIFACTS, RECORDS
from sparse import SparseCircuit
from protocol import SAMPLE, call, reply


def stats(ns):
    ms=sorted(v/1e6 for v in ns)
    return dict(n=len(ms),median_ms=round(median(ms),6),
                p95_ms=round(ms[(95*len(ms)-1)//100],6),samples_ns=ns)


def measure(gpu, funcs, n):
    # Rotate execution order. Each timed call includes synchronous output readback.
    elapsed={k:[] for k in funcs}
    order=list(funcs)
    for i in range(n+5):
        for k in order:
            gpu.direct=k=="gl_direct"
            start=perf_counter_ns()
            funcs[k]()
            delta=perf_counter_ns()-start
            if i>=5:
                elapsed[k].append(delta)
        order=order[1:]+order[:1]
    gpu.direct=False
    return {k:stats(v) for k,v in elapsed.items()}


def additional(t):
    rng=random.Random(331)
    for i in range(521):
        a,b=(rng.randrange(10**rng.randint(1,12)) for _ in range(2))
        op="*+-"[i%3]
        if i%5==0:
            a=999999999999
        if i%7==0:
            b=10**(i%12)
        value=str({"*":a*b,"+":a+b,"-":a-b}[op])
        text=f"{a:012d}{op}{b:012d}" if i%2==0 else f"{a}{op}{b}"
        yield "random",t.encode(call(text),add_special_tokens=False).ids,value


@torch.inference_mode()
def run(gpu):
    print(gpu.info,flush=True)
    t=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    ref=FrontCircuit()
    data=list(samples(t))+list(additional(t))
    # Prepend a null window so that an initial empty read is tested too.
    windows=torch.tensor([[0]*49]+[([0]*49+ids)[-49:][::-1] for _,ids,_ in data])
    state=ref.new_state()
    gold=torch.cat([ref(w,state.memory).float() for w in windows.split(32)])
    print("dense oracle",gold.shape,flush=True)
    for direct in (True,False,True,False):
        gpu.direct=direct
        mem=gpu.new_state().memory
        rows=gpu(windows,mem)
        bad=(rows!=gold).nonzero()
        if bad.numel():
            i,j=bad[0].tolist()
            raise AssertionError((direct,i,j,rows[i].tolist(),gold[i].tolist(),bad.tolist()[:50]))
        for row,(_,ids,value) in zip(rows[1:],data):
            assert row[0]==int(value is not None)
            if value is not None:
                assert gpu.serialize(row).tolist()==reply(t,value)
        print("raw outputs matched, direct=",direct,flush=True)
    suite=check(gpu)
    # Switch programs in one GL context and check that neither C nor RV
    # fallback overwrites the front register.
    frame=torch.tensor(t.encode(call(SAMPLE),add_special_tokens=False).ids)
    single=frame.flip(0)[None,:]
    assert single.shape==(1,49)
    st=gpu.new_state()
    gpu.consume(frame,st)
    saved=gpu.read_last(st)
    cross={}
    for control in ("c","rv"):
        ans=gpu.device_gl.run(["1/3+1/6","12*34+56*78"],control)
        assert ans==["1/2","4776"]
        assert torch.equal(saved,gpu.read_last(st))
        cross[control]=ans
    # A new cache may reuse the same device slot. It must never see stale data.
    slot=st.memory.slot
    del st
    new=gpu.new_state()
    assert new.memory.slot==slot and gpu.read_last(new) is None
    mem=ref.new_state().memory
    gmem=gpu.new_state().memory
    dense_row=ref(single,mem)
    assert torch.equal(dense_row.float(),gpu(single,gmem))
    times=measure(gpu,dict(dense_cpu=lambda:ref(single,mem),
                       gl_direct=lambda:gpu(single,gmem),gl_shared=lambda:gpu(single,gmem)),51)
    blank=torch.zeros_like(single)
    # Read back after every event, including misses. The old implementation
    # uses an explicit all-zero input and traverses every arithmetic layer.
    probe=gpu.new_state().memory
    for x in windows.split(1):
        gpu(x,probe)
        fast=gpu(None,probe)
        assert torch.equal(fast,gpu(blank,probe))
    reads=measure(gpu,dict(full=lambda:gpu(blank,gmem),fast=lambda:gpu(None,gmem)),101)
    # Include windowing, serialization and reply cancellation/echo processing.
    output=torch.tensor(reply(t,"121932631136585886175176"))
    def cycle():
        gpu.consume(frame,new)
        gpu.consume(output,new)
    full=measure(gpu,dict(gl_shared=cycle),101)
    record=dict(hardware=gpu.info,torch=str(torch.__version__),threads=torch.get_num_threads(),
                graph=gpu.layout,hashes=dict(
                    **{"sparse.safetensors":hashlib.sha256((ARTIFACTS/"sparse.safetensors").read_bytes()).hexdigest()},
                    **{n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ("sparse.comp","sparse_gl.c")}),
                events=len(windows),values_per_pass=gold.numel(),passes_per_mode=2,raw_differences=0,
                random_cases=521,protocol={k:suite[k] for k in
                ("cases","accepted","requested","checks","differences","isolated_sessions","cancellation")},
                reuse_cleared=True,fallback=cross,retained_after_fallback=True,
                arithmetic=times,frame_without_text=full,read=reads,read_checks=len(windows))
    for label,group in (("core",times),("frame",full),("read",reads)):
        for k,v in group.items():
            print(label,k,v["median_ms"],v["p95_ms"],flush=True)
    (RECORDS/"bench_gl.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    gpu=SparseCircuit()
    try:
        run(gpu)
    finally:
        gpu.close()
