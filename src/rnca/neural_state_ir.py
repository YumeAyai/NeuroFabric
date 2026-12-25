"""Typed RNCA IR and conservative CPU reference lowering."""
from dataclasses import dataclass
import importlib
import numpy as np

roundoff = importlib.import_module("09_predictive_error_contract")
predict = importlib.import_module("10_contract_scheduler").candidate


@dataclass(frozen=True)
class Representation:
    state: np.ndarray
    keys: np.ndarray


@dataclass(frozen=True)
class Transform:
    slot: int
    value: np.ndarray
    protect: tuple[int, ...] = ()


@dataclass(frozen=True)
class Contract:
    read_error: float
    protected_drift: float


@dataclass(frozen=True)
class Schedule:
    batches: tuple[tuple[int, ...], ...]
    precisions: tuple[str, ...]
    error_bound: float


def geometry(keys, transform):
    key = keys[:, transform.slot]
    if transform.protect:
        fixed = keys[:, transform.protect]
        if not np.all(np.isin(fixed, (-1., 0., 1.))):
            raise ValueError("strict protection currently requires coordinate keys")
        projection = key.copy()
        projection[np.any(fixed != 0, axis=1)] = 0
    else:
        projection = key
    scale = float(key @ projection)
    if scale == 0:
        raise ValueError("target lies in protected subspace")
    return projection / scale


def independent(keys, directions, transforms, left, right):
    a,b=transforms[left],transforms[right]
    return (a.slot != b.slot and directions[left] @ keys[:,b.slot] == 0
            and directions[right] @ keys[:,a.slot] == 0)


def lower(representation, transforms, contract):
    """Greedy reference planner, preserving source order for dependent writes."""
    keys = representation.keys
    # Exact coordinate algebra is the first supported admission domain.
    if (not np.all(np.isin(keys, (0., 1.))) or
        not np.all(keys.sum(axis=0) == 1) or
        not np.all(keys.sum(axis=1) <= 1)):
        raise ValueError("reference lowering requires unique coordinate keys")
    if not (np.isfinite(representation.state).all() and
            np.isfinite(contract.read_error) and np.isfinite(contract.protected_drift)
            and min(contract.read_error,contract.protected_drift)>=0):
        raise ValueError("invalid state or contract")
    directions = [geometry(keys,op) for op in transforms]
    state = representation.state.copy()
    batches,precisions=[],[]
    error = 0.
    cursor = 0
    while cursor < len(transforms):
        group = []
        protected = set()
        for index in range(cursor,min(cursor+8,len(transforms))):
            op=transforms[index]
            if op.slot in protected or any(transforms[i].slot in op.protect for i in group):
                break
            if any(not independent(keys,directions,transforms,i,index) for i in group):
                break
            group.append(index)
            protected.update(op.protect)
        chosen = None
        for width in range(len(group),0,-1):
            batch=group[:width]
            k=keys[:,[transforms[i].slot for i in batch]]
            v=np.column_stack([transforms[i].value for i in batch])
            w=np.column_stack([directions[i] for i in batch])
            budget=min(contract.read_error,contract.protected_drift/2) if any(
                transforms[i].protect for i in batch) else contract.read_error
            for precision in (np.float16,np.float32,np.float64):
                bound=predict(state,k,v,w,precision,error)
                if np.isfinite(bound) and bound<=budget:
                    chosen=(batch,k,v,w,precision,bound)
                    break
            if chosen is not None:
                break
        if chosen is None:
            raise ValueError(f"contract cannot be satisfied at transform {cursor}")
        batch,k,v,w,precision,error=chosen
        state=roundoff.execute(state,k,v,w,precision).astype(float)
        batches.append(tuple(batch))
        precisions.append(precision.__name__)
        cursor+=len(batch)
    return state,Schedule(tuple(batches),tuple(precisions),error)
