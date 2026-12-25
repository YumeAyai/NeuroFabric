"""Predict roundoff for fl(S + (V - S K) W^T), from rounded operands.

Model: round-to-nearest, ordinary dot products, finite normal range.
Unrounded state and storage conversion are separate scheduler obligations.
"""
import json
import numpy as np


def gamma(length,u):
    if length*u>=1:
        return float("inf")
    return length*u/(1-length*u)


def contract(state,keys,values,directions,precision):
    """Frobenius bound without evaluating the update residual."""
    u=float(np.finfo(precision).eps)/2
    s,k,v,w=(float(np.linalg.norm(x)) for x in (state,keys,values,directions))
    dot=gamma(state.shape[1],u)*s*k
    residual=dot+u*(v+s*k+dot)
    residual_magnitude=v+s*k+residual
    product=gamma(keys.shape[1],u)*residual_magnitude*w
    addition=u*(s+(1+gamma(keys.shape[1],u))*residual_magnitude*w)
    return residual*w+product+addition


def execute(state,keys,values,directions,precision):
    s,k,v,w=(x.astype(precision) for x in (state,keys,values,directions))
    return s+(v-s@k)@w.T


def ideal(state,keys,values,directions):
    return state+(values-state@keys)@directions.T


def main():
    for seed in range(19001,19006):
        rng=np.random.default_rng(seed)
        for d in (16,64,128):
            for width in (1,4,8):
                for scale in (.125,1.,8.):
                    raw=(scale*rng.normal(size=(4,d)),rng.normal(size=(d,width))/np.sqrt(d),
                         rng.normal(size=(4,width)),rng.normal(size=(d,width))/np.sqrt(d))
                    for p in (np.float16,np.float32):
                        operands=tuple(x.astype(p).astype(np.float64) for x in raw)
                        prediction=contract(*operands,p)
                        actual=float(np.linalg.norm(execute(*operands,p)-ideal(*operands)))
                        assert actual<=prediction
                        for budget in (1e-6,1e-4,1e-2,1.):
                            print(json.dumps(dict(seed=seed,d=d,width=width,state_scale=scale,
                                precision=p.__name__,budget=budget,bound=prediction,error=actual,
                                accepted=prediction<=budget,false_accept=prediction<=budget<actual,
                                tightness=prediction/actual if actual else None)))
if __name__=="__main__":
    main()
