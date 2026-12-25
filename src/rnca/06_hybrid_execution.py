"""Synthetic embedding retrieval with exact int64 payload aggregation."""
import json
from statistics import median
from time import perf_counter
import torch


def run(device):
    rng = torch.Generator().manual_seed(16001)
    keys = torch.randn(8192,64,generator=rng).to(device)
    query = torch.randn(64,64,generator=rng).to(device)
    payload = torch.randint(-10**12,10**12,(8192,),generator=rng).to(device)
    packed = torch.empty(keys.nbytes+payload.nbytes, dtype=torch.uint8,device=device)
    packed_keys = packed[:keys.nbytes].view(torch.float32).reshape_as(keys)
    packed_payload = packed[keys.nbytes:].view(torch.int64)
    packed_keys.copy_(keys)
    packed_payload.copy_(payload)
    def compute(k,p):
        ids = (query@k.T).topk(16).indices
        return ids,p[ids].sum(dim=1)
    ids, exact = compute(keys,payload)
    reference = [sum(int(x) for x in row) for row in payload[ids].cpu().tolist()]
    assert exact.cpu().tolist() == reference
    def sync():
        if device=="cuda":
            torch.cuda.synchronize()
    def bench(k,p):
        for _ in range(5):
            compute(k,p)
        sync()
        times=[]
        for _ in range(30):
            start=perf_counter()
            got_ids,got=compute(k,p)
            sync()
            times.append((perf_counter()-start)*1000)
        assert torch.equal(got_ids,ids) and torch.equal(got,exact)
        return median(times)
    print(json.dumps(dict(device=device,separate_ms=bench(keys,payload),
        packed_ms=bench(packed_keys,packed_payload), exact_sums=len(reference),
        separate_bytes=keys.nbytes+payload.nbytes,packed_bytes=packed.nbytes,
        storage_allocations_separate=2,storage_allocations_packed=1)))
if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        run("cpu")
        if torch.cuda.is_available():
            run("cuda")
