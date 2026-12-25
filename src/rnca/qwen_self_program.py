"""Local Qwen -> RASM interpreter -> Qwen, with a narrow source protocol."""
import argparse
import json
from pathlib import Path
import re
import sys

import torch
from tokenizers import Tokenizer

from rasm import run

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"qwen_front"))
from front import load

SOURCE = re.compile(r"[+*-][0-9]{1,10} [0-9]{1,10}(?:\n[+*-][0-9]{1,10} [0-9]{1,10}){0,7}")
SYSTEM = (
    "You are a compiler for a tiny calculator. Convert the user's arithmetic "
    "request into source code, without doing the calculation. Emit only source. "
    "Each line has an operator (+, -, or *) immediately followed by the first "
    "unsigned decimal operand, one space, then the second operand. "
    "Examples: 'add 9 and 4' -> +9 4; 'subtract 3 from 8' -> -8 3; "
    "'multiply 5 by 17' -> *5 17. No markdown or explanation."
)


class LocalCompiler:
    def __init__(self, base, device):
        self.tokenizer=Tokenizer.from_file(str(base/"tokenizer.json"))
        self.model=load(base=base,device=device,install=False)
        self.device=device
        self.eos=self.tokenizer.token_to_id("<|im_end|>")

    @torch.inference_mode()
    def complete(self, system, user, limit):
        prompt=(f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{user}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        ids=self.tokenizer.encode(prompt,add_special_tokens=False).ids
        source=torch.tensor([ids],device=self.device)
        result=self.model.generate(source,max_new_tokens=limit,do_sample=False,
                                   eos_token_id=self.eos,pad_token_id=self.eos)
        generated=result[0,len(ids):].tolist()
        stopped=bool(generated and generated[-1]==self.eos)
        if stopped:
            generated.pop()
        return self.tokenizer.decode(generated,skip_special_tokens=False),stopped


def execute(compiler, request, device, summarize):
    attempts=[]
    feedback=request
    for _ in range(3):
        raw,stopped=compiler.complete(SYSTEM,feedback,64)
        source=raw.strip()
        attempts.append(dict(model_output=raw,completed=stopped))
        if stopped and SOURCE.fullmatch(source):
            break
        feedback=(f"Original task: {request}\n"
                  f"Rejected draft: {raw!r}\n"
                  "Use symbolic calculator syntax. The first character must be "
                  "+, -, or *. Example source for adding 9 and 4: +9 4. "
                  "Now emit only the corrected source.")
    else:
        return dict(request=request,attempts=attempts,status="source_rejected")
    row=dict(request=request,attempts=attempts)
    transcript=run((HERE/"bootstrap_calc.rnca").read_text(),device,
                   input_bytes=source.encode("ascii"))
    row.update(source=source,interpreter_output=transcript)
    if not transcript or transcript[-1]!=0:
        return dict(row,status="interpreter_rejected")
    row.update(status="executed",results=transcript[:-1])
    if summarize:
        reply,_=compiler.complete("Report the supplied machine result verbatim. "
                                   "Do not recompute it.",
                                   f"Request: {request}\nMachine result: {transcript[:-1]}",24)
        row["model_reply_raw"]=reply
        # Model-written prose is observational. The interpreter result is authoritative.
        row["model_reply_matches_machine"] = reply.strip() == json.dumps(transcript[:-1])
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--summarize",action="store_true")
    parser.add_argument("requests",nargs="+")
    args=parser.parse_args()
    compiler=LocalCompiler(args.base,args.device)
    success=True
    for request in args.requests:
        row=execute(compiler,request,args.device,args.summarize)
        print(json.dumps(row,ensure_ascii=False),flush=True)
        success &= row["status"]=="executed"
    return 0 if success else 1


if __name__=="__main__":
    raise SystemExit(main())
