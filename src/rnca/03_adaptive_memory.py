"""Paired held-out replay of empirical RNCA allocation policies."""
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np


def replay(keys, initial, updates, precision, width, budget, next_config):
    start = perf_counter()
    inverse = np.linalg.pinv(keys)
    truth = initial.copy()
    state = (truth @ inverse).astype(precision)
    master_keys, master_inverse = keys, inverse
    keys, inverse = keys.astype(precision), inverse.astype(precision)
    work = checks = accepted = 0
    peak = 0.
    offset = 0
    transitions = []
    while offset < len(updates):
        if offset == 100:
            next_precision, next_width = next_config
            if (next_precision, next_width) != (precision, width):
                precision, width = next_precision, next_width
                state = state.astype(precision)
                keys = master_keys.astype(precision)
                inverse = master_inverse.astype(precision)
                transitions.append(dict(update=offset, precision=precision, width=width))
        end = min(offset + width, 100 if offset < 100 else len(updates))
        batch = updates[offset:end]
        slots = np.array([slot for slot, _ in batch])
        assert len(set(slots)) == len(slots)
        values = np.stack([value for _, value in batch], axis=1)
        state += (values.astype(precision) - state @ keys[:, slots]) @ inverse[slots]
        truth[:, slots] = values
        err = np.linalg.norm(state.astype(float) @ keys.astype(float)-truth)/np.linalg.norm(truth)
        peak = max(peak, float(err))
        checks += 1
        work += 4 * state.shape[0] * state.shape[1] * len(batch)
        if peak <= budget:
            accepted += len(batch)
        offset = end
    return dict(valid_prefix_updates=accepted, peak_error=peak, update_flops=work,
                audit_checks=checks, transitions=transitions, audit_truth_bytes=truth.nbytes,
                master_metadata_bytes=master_keys.nbytes+master_inverse.nbytes, state_bytes=state.nbytes,
                metadata_bytes=keys.nbytes+inverse.nbytes, execution_ms=1000*(perf_counter()-start))


def main():
    rows = json.loads(Path("work/rnca-stability-summary.json").read_text())
    evidence = [r for r in rows if r["d"]==32 and r["n"]==24]
    policies = {
        "Static": (False, False, False),
        "Precision-Adaptive": (True, False, False),
        "Batch-Adaptive": (False, True, False),
        "Geometry-Adaptive": (False, False, True),
        "Joint-Adaptive": (True, True, True),
    }
    for seed in range(12001,12006):
        rng = np.random.default_rng(seed)
        initial = rng.normal(size=(2,24))
        updates = [(i%24, rng.normal(size=2)) for i in range(1000)]
        for spectrum in (10, 100, 10000):
            u,_ = np.linalg.qr(rng.normal(size=(32,24)))
            v,_ = np.linalg.qr(rng.normal(size=(24,24)))
            original = (u*np.geomspace(1,1/spectrum,24))@v.T
            original /= np.linalg.norm(original,axis=0)
            for budget in (1e-6,1e-4,1e-2):
                for name,(adaptive_p,adaptive_b,adaptive_g) in policies.items():
                    start=perf_counter()
                    keys=original
                    condition=float(np.linalg.cond(keys))
                    def candidates(k, horizon):
                        return sorted((r for r in evidence if
                            r["updates"]==horizon and r["key_family"] in (100.,10000., "random", "orthogonal")
                            and abs(r["max_sampled_condition"]-k) <= 0.5*k
                            and r["worst_sampled_error"] is not None
                            and r["worst_sampled_error"]<=budget
                            and r["precision"] in (("fp32","fp64") if adaptive_p else ("fp32",))
                            and r["requested_width"] in ((1,2,4,8,16) if adaptive_b else (8,))),
                            key=lambda r:(r["precision"]=="fp64",-r["requested_width"]))
                    options = candidates(condition, 1000)
                    reallocated = adaptive_g and not options
                    if reallocated:
                        keys = np.linalg.qr(original)[0]
                        condition=float(np.linalg.cond(keys))
                        options=candidates(condition, 1000)
                    precision=("float64" if adaptive_p else "float32")
                    width=8
                    if options:
                        precision={"fp32":"float32","fp64":"float64"}[options[0]["precision"]]
                        width=options[0]["requested_width"]
                    elif adaptive_b:
                        width=1
                    final_config = (precision, width)
                    early = candidates(condition, 100)
                    if early and (adaptive_p or adaptive_b):
                        precision = {"fp32":"float32","fp64":"float64"}[early[0]["precision"]]
                        width = early[0]["requested_width"]
                    decision_ms=1000*(perf_counter()-start)
                    result=replay(keys,initial,updates,precision,width,budget,final_config)
                    print(json.dumps(dict(seed=seed,spectrum=spectrum,budget=budget,policy=name,
                        condition=condition,precision=precision,width=width,reallocated=reallocated,
                        empirical_match=bool(options),decision_ms=decision_ms, **result)),flush=True)


if __name__=="__main__":
    main()
