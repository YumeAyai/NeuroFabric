"""Same-process, alternating engine comparison. All buffers initialized per run."""
import json
from pathlib import Path
import random
import statistics
from time import perf_counter
import torch
from metal_backend import Session,SOURCE,library

source=(SOURCE/'gcd.rnca').read_text()
engines=('baseline','wide','coop16','coop16x256','coop16x512')
sessions={e:Session(slots=1,cells=1,engine=e) for e in engines}
report={}
for engine,session in sessions.items():
    start=perf_counter()
    result=session.execute(source)
    torch.mps.synchronize()
    assert result['error']==0 and result['output']==[21],(engine,result)
    report[engine]=dict(first_call_ms=(perf_counter()-start)*1000,samples=[],metrics={k:result[k] for k in ('machine_launches','fp64_services','instructions')})
for _ in range(2):
    for session in sessions.values(): session.execute(source)
rng=random.Random(2312)
for repeat in range(10):
    order=list(engines)
    rng.shuffle(order)
    for engine in order:
        torch.mps.synchronize()
        start=perf_counter()
        result=sessions[engine].execute(source)
        torch.mps.synchronize()
        elapsed=(perf_counter()-start)*1000
        assert result['error']==0 and result['output']==[21],(engine,result)
        report[engine]['samples'].append(elapsed)
for engine,row in report.items():
    row['warm_median_ms']=statistics.median(row['samples'])
    print(engine,row['warm_median_ms'],flush=True)
Path(__file__).with_name('ablation.json').write_text(json.dumps(report,indent=2))
