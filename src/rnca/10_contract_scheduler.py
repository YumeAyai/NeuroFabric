"""Schedule commuting writes with budgeted operand casts and roundoff."""
import importlib
import json
import numpy as np

c=importlib.import_module("09_predictive_error_contract")


def candidate(state,k,v,w,p,error):
    rounded=tuple(x.astype(p).astype(float) for x in (state,k,v,w))
    s0,k0,v0,w0=rounded
    # Propagate incoming state error through the exact affine linear part.
    gain=np.linalg.norm(np.eye(state.shape[1])-k@w.T,ord=2)
    cast=(np.linalg.norm(s0-state)*gain
          +(np.linalg.norm(v0-v)+np.linalg.norm(s0)*np.linalg.norm(k0-k))*np.linalg.norm(w)
          +(np.linalg.norm(v0)+np.linalg.norm(s0)*np.linalg.norm(k0))*np.linalg.norm(w0-w))
    return float(error*gain+cast+c.contract(*rounded,p))


def run(seed,budget,policy):
    rng=np.random.default_rng(seed)
    d=32
    state=rng.normal(size=(4,d))
    original=state.copy()
    keys=np.eye(d)
    values=rng.normal(size=(4,d))
    # One write per slot means all transformations commute exactly.
    remaining=list(range(d))
    error=0.
    schedule=[]
    while remaining:
        options=[]
        widths=(8,4,2,1) if policy=="contract" else (8,)
        precisions=(np.float16,np.float32,np.float64) if policy=="contract" else (np.float32,)
        ordered=[remaining]
        by_value=sorted(remaining,key=lambda slot:np.linalg.norm(values[:,slot]))
        if policy=="contract" and by_value!=remaining:
            ordered.append(by_value)
        for order in ordered:
            for width in widths:
                slots=order[:width]
                k=keys[:,slots]
                v=values[:,slots]
                for p in precisions:
                    bound=candidate(state,k,v,k,p,error)
                    if bound<=budget or policy=="static":
                        options.append((len(slots),np.dtype(p).itemsize,bound,p,slots))
        if not options:
            break
        _,_,error,p,slots=min(options,key=lambda row:(row[1],-row[0],row[2]))
        k=keys[:,slots]
        state=c.execute(state,k,values[:,slots],k,p).astype(float)
        schedule.append(dict(slots=slots,precision=p.__name__,bound=error))
        remaining=[slot for slot in remaining if slot not in slots]
    updated=[slot for step in schedule for slot in step["slots"]]
    original[:,updated]=values[:,updated]
    observed=float(np.linalg.norm(state-original))
    assert observed<=error+1e-12
    return dict(seed=seed,budget=budget,policy=policy,updates=len(updated),
                launches=len(schedule),observed=observed,bound=error,
                false_accept=policy=="contract" and observed>budget,
                within_budget=observed<=budget,schedule=schedule)


if __name__=="__main__":
    for seed in range(20001,20006):
        for budget in (1e-7,1e-5,1e-3,.1,1.):
            for policy in ("static","contract"):
                print(json.dumps(run(seed,budget,policy)))
