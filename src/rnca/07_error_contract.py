"""Compose affine perturbation bounds using independently measured local defects."""
import json
import numpy as np


def main():
    for seed in range(17001,17006):
        rng=np.random.default_rng(seed)
        for precision in (np.float32,np.float16):
            for gain in (.85,1.,1.15):
                exact=rng.normal(size=(4,16))
                actual=exact.astype(precision)
                query=rng.normal(size=16)
                bound=float(np.linalg.norm(actual-exact))
                max_ratio=0.
                max_read=0.
                steps=64
                for _ in range(steps):
                    a=gain*np.linalg.qr(rng.normal(size=(16,16)))[0]
                    b=rng.normal(size=(4,16))*.01
                    local_ideal=actual.astype(float)@a+b
                    next_actual=(actual@a.astype(precision)+b.astype(precision)).astype(precision)
                    defect=float(np.linalg.norm(next_actual-local_ideal))
                    bound=float(np.linalg.norm(a,ord=2))*bound+defect
                    exact=exact@a+b
                    actual=next_actual
                    read_error=float(np.linalg.norm((actual-exact)@query))
                    read_bound=bound*float(np.linalg.norm(query))
                    assert read_error <= read_bound+1e-12
                    max_ratio=max(max_ratio,read_error/read_bound)
                    max_read=max(max_read,read_error)
                print(json.dumps(dict(seed=seed,precision=precision.__name__,gain=gain,steps=steps,
                    max_observed_read_error=max_read,final_read_bound=read_bound,
                    max_observed_over_bound=max_ratio,
                    defect_source="measured against float64 local step")))
if __name__=="__main__":
    main()
