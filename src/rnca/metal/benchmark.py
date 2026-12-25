"""Synchronized wall-clock first-call and warmed end-to-end comparison."""
import argparse
import json
from pathlib import Path
import statistics
from time import perf_counter
import numpy as np
import torch
from metal_backend import Session,run,SOURCE,library,prepare,ENGINE_CONFIG
from cpu_reference import CPUReference
from rasm import run as cpu_run
import grouped_mps


def measure(fn,expected,repeats):
    def once():
        torch.mps.synchronize()
        start=perf_counter()
        result=fn()
        torch.mps.synchronize()
        elapsed=(perf_counter()-start)*1000
        value=result['output'] if isinstance(result,dict) else result
        if isinstance(result,dict) and result['error']:
            raise AssertionError(result)
        if value!=expected:
            raise AssertionError((value,expected))
        return elapsed,result
    first,result=once()
    for _ in range(2):
        once()
    times=[once()[0] for _ in range(repeats)]
    info=dict(first_call_ms=first,warm_median_ms=statistics.median(times),
              warm_min_ms=min(times),warm_max_ms=max(times),samples=times)
    if isinstance(result,dict):
        info['metrics']={k:result[k] for k in ('machine_launches','fp64_services',
                                             'branch_readbacks','instructions','gpu_event_ms','cpu_fp64_seconds') if k in result}
    return info


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--repeats',type=int,default=10)
    args=parser.parse_args()
    if args.repeats<1:
        parser.error('positive repeats required')
    report=dict(torch=torch.__version__,device='mps',fallback=False,
                timing='synchronized end-to-end wall clock; allocation, input upload and result readback included',
                notes=['First-call timings are not independent fresh-process comparisons.',
                       'Grouped MPS and Metal both cache weight preparation across warm repeats.',
                       'FP64 hybrid services synchronize explicitly; CPU reference shares service math.'])
    start=perf_counter()
    library()
    torch.mps.synchronize()
    report['metal_shader_compile_ms']=(perf_counter()-start)*1000
    cases={}
    for name in ('fibonacci','factorial','gcd','bit_operations','branch_diamond'):
        source=(SOURCE/(name+'.rnca')).read_text()
        incoming=b'\x07' if name=='branch_diamond' else b''
        expected=cpu_run(source,input_bytes=incoming)
        executors={}
        sessions=Session(slots=1,cells=1,engine="optimized")
        results={
            'cpu_numpy':measure(lambda:cpu_run(source,input_bytes=incoming),expected,args.repeats),
            'grouped_mps_host_control':measure(lambda:grouped_mps.run_host_program(
                source,input_bytes=incoming,executors=executors),expected,args.repeats),
            'metal_device_control':measure(lambda:sessions.execute(source,input_bytes=incoming,profile=True),expected,args.repeats)}
        cases[name]=results
        print(json.dumps(dict(progress=name,results={k:v['warm_median_ms'] for k,v in results.items()})),flush=True)
    report['integer_programs']=cases
    # Both benchmarks preserve a committed object across calls and perform the
    # same successful continuous transaction (idempotent after first update).
    source='main:\nLOAD %v, 256, 0\nADD %v, %v, 1\nSTORE 256, 0, %v\nRUPDATE 257\nCOMMIT\nRPROJECT 257\nOUT 7\nHALT'
    setup='main:\nALLOC %a, 1, 1\nALLOC %b, 2, 0\nSTORE %a, 0, 41\nCOMMIT\nHALT'
    result={}
    for name,factory in [('cpu_reference',CPUReference),('metal_gpu_session_cpu_fp64',Session)]:
        session=factory(rows=1,dimension=3,slots=4,cells=2,protected=[1.,0.,0.],query=[0.,1.,0.],engine='optimized') if factory is Session else factory(rows=1,dimension=3,slots=4,cells=2,protected=[1.,0.,0.],query=[0.,1.,0.])
        session.add_direction([1.,1.,0.],[6.])
        assert session.execute(setup)['error']==0
        measured=measure(lambda:session.execute(source),[7],args.repeats)
        snapshot=session.snapshot()
        assert snapshot['state']==[[0.,6.,0.]],snapshot
        assert snapshot['objects'][0][3]==41+3+args.repeats,snapshot
        result[name]=measured
    report['strict_session']=result
    Path(__file__).with_name('performance.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(done=True,strict_session={k:v['warm_median_ms'] for k,v in result.items()})),flush=True)


if __name__=='__main__':
    main()
