"""Event-driven front circuit. Host scheduling sees frame boundaries only."""
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open
from transformers import Qwen3_5TextConfig, DynamicCache
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

HERE=Path(__file__).resolve().parent
ARTIFACTS=HERE.parents[1]/"outputs/weights"
RECORDS=HERE.parents[1]/"outputs/artifacts/qwen_front"
WEIGHTS=ARTIFACTS/"front.safetensors"


class ArithmeticBlock(nn.Module):
    """An exact zero attention residual has been removed at compile time."""
    def __init__(self,layer):
        super().__init__()
        self.post_attention_layernorm=layer.post_attention_layernorm
        self.mlp=layer.mlp

    def forward(self,x):
        return x+self.mlp(self.post_attention_layernorm(x))


@dataclass
class FrontState:
    memory: object  # HF DynamicCache or an executor-specific register
    history: torch.Tensor
    pending: torch.Tensor | None = None
    text_positions: int = 0
    executions: int = 0
    accepted: int = 0
    reads: int = 0


class FrontCircuit(nn.Module):
    def __init__(self,path=WEIGHTS):
        super().__init__()
        with safe_open(path,"pt") as f:
            self.desc=d=json.loads(f.metadata()["layout"])
            shapes=json.loads(f.metadata()["shapes"])
            if d["version"]!=1 or len(d["sizes"])!=11:
                raise ValueError("incompatible front circuit")
            for k in ("lookup","lags","cols","bank","outcols","ballast","vocabulary","prefix","suffix"):
                self.register_buffer(k,f.get_tensor(k))
            self.register_buffer("fields",torch.arange(len(self.lags)),persistent=False)
            self.layers=nn.ModuleList()
            for i,w in enumerate(d["sizes"]):
                cfg=Qwen3_5TextConfig(hidden_size=d["hidden"],num_hidden_layers=1,
                    layer_types=["linear_attention"],linear_num_key_heads=1,linear_num_value_heads=1,
                    intermediate_size=w,linear_key_head_dim=128,linear_value_head_dim=128,
                    linear_conv_kernel_dim=4,rms_norm_eps=1e-6)
                with torch.device("meta"):
                    layer=Qwen3_5DecoderLayer(cfg,0)
                    self.layers.append(ArithmeticBlock(layer) if i<10 else layer)
            self.cfg=cfg
            weights={}
            for k,shape in shapes.items():
                v=torch.zeros(shape,dtype=torch.bfloat16)
                v.view(-1)[f.get_tensor(k+".i").long()]=f.get_tensor(k+".v")
                weights[k.removeprefix("layers.")]=v
            self.layers.load_state_dict(weights,strict=True,assign=True)
        self.requires_grad_(False)
        self.eval()

    def new_state(self):
        return FrontState(DynamicCache(config=self.cfg),
                          self.lags.new_zeros(self.desc["window"]-1))

    def forward(self,windows,memory):
        if windows is None:
            windows=self.lags.new_zeros(1,self.desc["window"])
        # [events, 49] live text IDs, nearest token first. All operand
        # alignment, validity checks and arithmetic happen in the weights.
        codes=self.lookup[windows[:,self.lags]].long()
        x=self.bank.new_zeros((1,len(windows),self.desc["hidden"]))
        x[:,:,:len(self.ballast)]=self.ballast
        x[0,:,self.cols]=self.bank[codes,self.fields]
        for layer in self.layers[:-1]:
            x=layer(x)
        x=self.layers[-1](x,position_embeddings=None,past_key_values=memory)
        return x[0].index_select(-1,self.outcols)

    def serialize(self,row):
        # Protocol framing and compaction only. The learned-language logits
        # do not participate in digit selection or leading zero suppression.
        digits=row[3::2]
        mask=row[4::2]
        bits=torch.cat((row[:3],mask))
        exact=((bits==0)|(bits==1)).all() & (row[1]==1) & (mask[-1]==1)
        exact=exact & ((digits>=0)&(digits<=9)&(digits==digits.round())).all()
        if not exact.item():
            raise ArithmeticError("invalid circuit readout")
        sign=self.vocabulary[45:46][row[2:3].bool()]
        return torch.cat((self.vocabulary[self.prefix],sign,
                          self.vocabulary[48+digits[mask.bool()].long()],self.vocabulary[self.suffix]))

    def read_last(self,state):
        # A read-only event does not advance the text window or Qwen KV state.
        state.reads+=1
        row=self(None,state.memory)[0]
        if row[0].item()!=0:
            raise RuntimeError("read unexpectedly wrote a result")
        return self.serialize(row) if row[1].item() else None

    def consume(self,ids,state):
        """Return next-token IDs (-1 for language) and external-tool requests.

        Results are scheduled only while their actual prefix agrees with the
        cached reply. A mismatching teacher token cancels an incomplete reply.
        """
        if ids.ndim!=1 or not ids.numel():
            raise ValueError("expected one nonempty sequence")
        pred=torch.full_like(ids,-1)
        misses=torch.zeros_like(ids,dtype=torch.bool)
        ends=(ids==self.desc["tcc"]).nonzero().flatten()
        joined=torch.cat((state.history,ids))
        width=self.desc["window"]
        state.history=joined[-(width-1):].clone()
        state.text_positions+=ids.numel()
        if ends.numel():
            windows=joined.unfold(0,width,1).index_select(0,ends).flip(1)
            rows=self(windows,state.memory)
            state.executions+=len(ends)
        def advance(start,stop):
            reply=state.pending
            if reply is None or start>=stop:
                return
            n=min(stop-start,reply.numel())
            ok=(ids[start:start+n]==reply[:n]).long().cumprod(0).bool()
            take=min(n,reply.numel()-1)
            pred[start:start+take]=torch.where(ok[:take],reply[1:take+1],-1)
            state.pending=reply[n:] if n<len(reply) and ok[-1].item() else None
        pos=0
        for j,end in enumerate(ends.tolist()):
            advance(pos,end)
            state.pending=None
            if rows[j,0].item()==1:
                reply=self.serialize(rows[j])
                state.accepted+=1
                pred[end]=reply[0]
                state.pending=reply
            elif rows[j,0].item()==0:
                misses[end]=True
            else:
                raise ArithmeticError("invalid acceptance gate")
            pos=end+1
        advance(pos,ids.numel())
        return pred,misses
