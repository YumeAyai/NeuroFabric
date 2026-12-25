"""Streaming front-end demo on an explicitly requested P3 call."""
import argparse
from contextlib import ExitStack
import json
import sys
from time import perf_counter

import torch
from tokenizers import Tokenizer
from front import load, BASE, HERE
from protocol import frame


@torch.inference_mode()
def demo(args):
    t=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    model=load(device=args.device,executor=args.executor)
    cache=None
    hw=None
    with ExitStack() as stack:
        if args.executor=="gl":
            stack.callback(model.fabric.close)
        def fallback(ids):
            nonlocal hw
            if hw is None:
                sys.path.insert(0,str(HERE.parent/"gpu"))
                from bridge_gpu import GPUBridge
                from fabric import Fabric
                chip=model.fabric.device_gl if args.executor=="gl" else stack.enter_context(Fabric())
                hw=GPUBridge(chip,args.control,BASE/"tokenizer.json")
            return hw.dispatch([ids])[0]
        for expr in args.expressions:
            ids=t.encode(frame(expr),add_special_tokens=False).ids
            start=perf_counter()
            route,answer,cache,_=model.frame(ids,cache,None if args.internal_only else fallback)
            reply=t.decode(answer.tolist(),skip_special_tokens=False)
            row=dict(expression=expr,route=route,input_tokens=len(ids),output_tokens=len(answer),
                     response=reply or None,visible_cache=cache.get_seq_length(),
                     elapsed=round(perf_counter()-start,3))
            row["executor"]=args.executor
            if args.executor=="gl":
                row["device"]=model.fabric.info
            if route=="external":
                row.update(control=args.control,device=hw.device.info)
                if args.control=="rv-block":
                    row["rv_control"]=hw.device.stats["rv_control"]
            if args.read:
                saved=model.fabric.read_last(cache.front_state)
                row["last_internal"]=None if saved is None else t.decode(
                    saved.tolist(),skip_special_tokens=False).splitlines()[2]
            print(json.dumps(row,ensure_ascii=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("expressions",nargs="*",default=["123456789012*987654321098"])
    p.add_argument("--internal-only",action="store_true")
    p.add_argument("--executor",choices=["dense","gl"],default="dense")
    p.add_argument("--device",default="cpu")
    p.add_argument("--control",choices=["c","rv","rv-block"],default="rv")
    p.add_argument("--read",action="store_true")
    demo(p.parse_args())
