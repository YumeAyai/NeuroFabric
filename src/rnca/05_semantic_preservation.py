"""Protect designated reads while keeping input key geometry fixed."""
import json
import numpy as np


def main():
    for seed in range(15001, 15006):
        rng = np.random.default_rng(seed)
        keys = rng.normal(size=(32, 40))
        keys /= np.linalg.norm(keys, axis=0)
        state = rng.normal(size=(8, 32))
        desired = rng.normal(size=8)
        gram = keys.T @ keys
        for protected in (4, 16, 31, 32):
            fixed = keys[:, :protected]
            for overlap in (.2, .01, 0.):
                base = fixed[:, 0]
                # Create a target approaching the protected subspace.
                query = base + overlap * keys[:, -1]
                query /= np.linalg.norm(query)
                u, _, _ = np.linalg.svd(fixed, full_matrices=True)
                complement = u[:, protected:]
                projection = complement @ (complement.T @ query)
                residual = float(np.linalg.norm(projection))
                for policy in ("delta", "protected"):
                    if policy == "protected" and residual < 1e-10:
                        print(json.dumps(dict(seed=seed, protected=protected, overlap=overlap,
                                              policy=policy, feasible=False)))
                        continue
                    direction = query if policy == "delta" else projection / residual**2
                    new = state + np.outer(desired-state@query,direction)
                    old_drift = np.linalg.norm((new-state)@fixed)
                    target_error = np.linalg.norm(new@query-desired)
                    if policy == "protected":
                        assert old_drift < 1e-9 and target_error < 1e-9
                    print(json.dumps(dict(seed=seed,protected=protected,overlap=overlap,
                        policy=policy,feasible=True,protected_drift=float(old_drift),
                        target_error=float(target_error), direction_norm=float(np.linalg.norm(direction)),
                        unprotected_drift=float(np.linalg.norm((new-state)@keys[:,protected:])),
                        key_gram_drift=float(np.linalg.norm(keys.T@keys-gram)))))
if __name__ == "__main__":
    main()
