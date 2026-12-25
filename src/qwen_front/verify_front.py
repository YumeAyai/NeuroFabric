"""Run a real Qwen-0.8B prefill, generation and cache audit on CPU."""
import sys
import hashlib
import json
from time import perf_counter
import torch
from tokenizers import Tokenizer
from front import load, BASE, WEIGHTS
from lane import RECORDS
from protocol import SAMPLE, call, reply, EXPECTED_SHA


@torch.inference_mode()
def check():
    with (BASE/"model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==EXPECTED_SHA
    t=Tokenizer.from_file(str(BASE/"tokenizer.json"))
    ids=lambda text: t.encode(text,add_special_tokens=False).ids
    model=load(install=False)
    plain=torch.tensor([ids("The sky is blue. 计算与控制。")])
    before=model(plain,use_cache=False).logits
    old_head=model.lm_head
    gpu="--gl" in sys.argv
    model.install(executor="gl" if gpu else "dense")
    assert model.lm_head is old_head
    events=[]
    def record_front(mod,inputs):
        events.append(("front",1 if inputs[0] is None else int(inputs[0].size(0))))
    def record_text(mod,inputs,kwargs):
        events.append(("text",kwargs["input_ids"].size(1)))
    def record_logits(mod,inputs):
        events.append(("logits",inputs[0].numel()//model.config.hidden_size))
    hooks=[model.fabric.register_forward_pre_hook(record_front),
           model.model.register_forward_pre_hook(record_text,with_kwargs=True),
           model.lm_head.register_forward_pre_hook(record_logits)]
    after=model(plain,use_cache=False)
    assert torch.equal(before,after.logits)
    assert not after.fabric_owned.any() and all(k!="front" for k,_ in events)
    print("ordinary unchanged",events,flush=True)
    details=dict(sha256=EXPECTED_SHA,weights=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
                 plain_logit_entries=before.numel(),plain_max_diff=0,plain_events=events.copy(),
                 original_lm_head=True,device=str(model.device),torch=str(torch.__version__),
                 text_layers=len(model.model.layers),front=model.fabric.desc)
    events.clear()
    prompt=ids(call(SAMPLE))
    want=reply(t,"121932631136585886175176")
    start=perf_counter()
    route,response,cache,logits=model.frame(prompt)
    sec=perf_counter()-start
    assert route=="front" and response.tolist()==want
    assert events==[("front",1),("text",85),("logits",1)],events
    assert cache.get_seq_length()==85 and torch.isfinite(logits).all()
    details["frame"]=dict(seconds=round(sec,3),events=events.copy(),kv=cache.get_seq_length(),
                          response=t.decode(want,skip_special_tokens=False))
    print(details["frame"],flush=True)
    events.clear()
    saved=model.fabric.read_last(cache.front_state)
    assert torch.equal(response,saved) and events==[("front",1)] and cache.get_seq_length()==85
    details["read"]=dict(events=events.copy(),kv=cache.get_seq_length())
    events.clear()
    # No tool response is passed to generate. HF calls the model causally.
    x=torch.tensor([prompt])
    start=perf_counter()
    gen=model.generate(x,attention_mask=torch.ones_like(x),do_sample=False,
        max_new_tokens=len(want),use_cache=True,pad_token_id=t.token_to_id("<|endoftext|>"))
    sec=perf_counter()-start
    assert gen[0,len(prompt):].tolist()==want
    counts={k:sum(x==k for x,n in events) for k in ("front","text","logits")}
    assert counts==dict(front=1,text=36,logits=0),counts
    details["generate"]=dict(seconds=round(sec,3),calls=counts,reply_ids=want)
    print("greedy",details["generate"],flush=True)
    # Check next-language output against forcing the same transcript through
    # the unmodified text stack in exactly the same chunk layout.
    text=torch.cat((x,response[None,:]),dim=1)
    ref=model.model(input_ids=text,use_cache=False)
    ref_logits=model.lm_head(ref.last_hidden_state[:,-1])
    assert torch.equal(ref_logits,logits), (ref_logits-logits).abs().max()
    details["handover"]=dict(entries=logits.numel(),max_abs_delta=0)
    events.clear()
    for expr,val in [("1/3",None),("7-12","-5"),("999999999999+1","1000000000000")]:
        frame_ids=ids(call(expr))
        last=cache.get_seq_length()
        route,answer,cache,_=model.frame(frame_ids,cache)
        assert answer.tolist()==(reply(t,val) if val is not None else [])
        assert cache.get_seq_length()==last+len(frame_ids)+len(answer)
        saved=model.fabric.read_last(cache.front_state)
        if val is None:
            assert route=="tool_requested" and torch.equal(saved,response)
        else:
            assert route=="front" and torch.equal(saved,answer)
        details.setdefault("continued",[]).append(dict(expr=expr,route=route,value=val,kv=cache.get_seq_length()))
        print(expr,route,flush=True)
    for hook in hooks:
        hook.remove()
    if gpu:
        details.update(executor="gl",hardware=model.fabric.info,program=model.fabric.layout)
        model.fabric.close()
    (RECORDS/("verification_gl.json" if gpu else "verification.json")).write_text(json.dumps(details,indent=2)+"\n")


if __name__=="__main__":
    check()
