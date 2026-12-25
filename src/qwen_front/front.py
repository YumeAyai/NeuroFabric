"""Qwen3.5 with an event-driven arithmetic circuit before the text tower."""
from pathlib import Path
import torch
from transformers import Qwen3_5ForCausalLM, DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast
from lane import FrontCircuit, HERE, WEIGHTS
from base import BASE, load as load_checkpoint


class FrontQwen(Qwen3_5ForCausalLM):
    def install(self,head=WEIGHTS,*,dtype=torch.bfloat16,executor='dense'):
        if hasattr(self,"fabric"):
            raise ValueError("front already installed")
        if executor=="gl":
            if self.device.type!="cpu":
                raise ValueError("the GL backend expects the text stack on CPU")
            from sparse import SparseCircuit
            self.fabric=SparseCircuit(head)
        elif executor=="dense":
            self.fabric=FrontCircuit(head).to(device=self.device,dtype=dtype)
        else:
            raise ValueError("unknown executor")
        if self.fabric.lookup.numel()!=self.config.vocab_size:
            raise ValueError("vocabulary mismatch")
        return self.eval()

    def _state(self,cache):
        if cache is None:
            return self.fabric.new_state()
        if not isinstance(cache,DynamicCache):
            raise ValueError("use a fresh DynamicCache for each conversation")
        if cache.get_seq_length()==0:
            cache.front_state=self.fabric.new_state()
        if not hasattr(cache,"front_state") or cache.front_state.text_positions!=cache.get_seq_length():
            raise ValueError("text cache and arithmetic state must belong to the same stream")
        return cache.front_state

    def forward(self,input_ids=None,attention_mask=None,position_ids=None,past_key_values=None,
                inputs_embeds=None,labels=None,use_cache=None,logits_to_keep=0,**kwargs):
        if not hasattr(self,"fabric"):
            return super().forward(input_ids=input_ids,attention_mask=attention_mask,
                position_ids=position_ids,past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,labels=labels,use_cache=use_cache,
                logits_to_keep=logits_to_keep,**kwargs)
        if self.training or input_ids is None or inputs_embeds is not None or labels is not None:
            raise ValueError("inference requires input_ids in eval mode")
        if input_ids.ndim!=2 or input_ids.size(0)!=1 or (
                attention_mask is not None and not attention_mask.bool().all()):
            raise ValueError("one unpadded stream per cache")
        use_cache=self.config.use_cache if use_cache is None else use_cache
        if past_key_values is not None and not use_cache:
            raise ValueError("cache supplied with use_cache=False")
        if use_cache and past_key_values is None:
            past_key_values=DynamicCache(config=self.config)
        state=self._state(past_key_values)
        pred,miss=self.fabric.consume(input_ids[0],state)
        # The original model sees all visible text exactly once. Internal
        # operations have no text ID, KV cache entry or RoPE position.
        out=self.model(input_ids=input_ids,attention_mask=attention_mask,
                       position_ids=position_ids,past_key_values=past_key_values,
                       use_cache=use_cache,**kwargs)
        sel=slice(-logits_to_keep,None) if isinstance(logits_to_keep,int) else logits_to_keep
        hidden=out.last_hidden_state[:,sel,:]
        pred=pred[sel]
        own=pred>=0
        if not own.any():
            logits=self.lm_head(hidden)
        else:
            # Omit the full vocabulary projection on deterministic positions.
            logits=hidden.new_full((1,pred.numel(),self.config.vocab_size),-torch.inf)
            logits[0,own,pred[own]]=0
            if (~own).any():
                logits[0,~own,:]=self.lm_head(hidden[0,~own,:])
        result=CausalLMOutputWithPast(logits=logits,past_key_values=out.past_key_values,
                        hidden_states=out.hidden_states,attentions=out.attentions)
        result.fabric_owned=own.unsqueeze(0)
        result.tool_requested=miss[sel].unsqueeze(0)
        return result

    @torch.inference_mode()
    def frame(self,ids,cache=None,fallback=None):
        """Process one complete trusted P3 frame. No reference response required.

        The arithmetic pass computes all reply IDs. The text model then
        consumes input and reply in one causal prefill. Return the next
        free language logits too, so the caller can resume generation.
        """
        if self.training:
            raise ValueError("inference only")
        ids=torch.as_tensor(ids,device=self.device,dtype=torch.long)
        d=self.fabric.desc
        if ids.ndim!=1 or len(ids)<2 or ids[0]!=d["tco"] or ids[-1]!=d["tcc"] or (
                (ids[1:-1]==d["tco"])|(ids[1:-1]==d["tcc"])).any():
            raise ValueError("expected a single complete frame")
        if cache is None:
            cache=DynamicCache(config=self.config)
        state=self._state(cache)
        if state.pending is not None:
            raise ValueError("finish the previous reply before batched prefill")
        _,miss=self.fabric.consume(ids,state)
        if miss[-1]:
            route="tool_requested"
            reply=ids.new_empty(0)
            if fallback is not None:
                reply=ids.new_tensor(fallback(ids.tolist()))
                route="external"
        else:
            reply=state.pending
            route="front"
        if reply.numel():
            if ((reply==d["tco"])|(reply==d["tcc"])).any():
                raise ValueError("nested tool frame")
            echoed,_=self.fabric.consume(reply,state)
            if route=="front" and (not torch.equal(echoed[:-1],reply[1:]) or echoed[-1]!=-1):
                raise AssertionError("reply scheduling mismatch")
        text=torch.cat((ids,reply)).unsqueeze(0)
        out=self.model(input_ids=text,past_key_values=cache,use_cache=True)
        logits=self.lm_head(out.last_hidden_state[:,-1,:])
        if state.text_positions!=cache.get_seq_length():
            raise AssertionError("visible text positions drifted")
        return route,reply,cache,logits


def load(base=BASE,device="cpu",install=True,executor="dense"):
    model=load_checkpoint(Path(base),WEIGHTS,device=device,install=False,model_cls=FrontQwen)
    return model.install(executor=executor) if install else model
